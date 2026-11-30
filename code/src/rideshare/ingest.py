"""Stage 2: download one TLC monthly file, keep Brooklyn Uber/Lyft pickups, write Parquet.

Cleaning rules (fixed for both years, see plan section 4.3):
  keep   hvfhs_license_num in (HV0003, HV0005)
  keep   PULocationID in the 61 Brooklyn zones
  drop   pickup_datetime is null
  drop   pickup_datetime outside the file's own year-month
  count only (do not drop): request after pickup, trip_time <= 0, trip_miles < 0, exact duplicates

Cost: the raw file (about 20M rows) is scanned twice, once for all the counts in a single
aggregation and once to write the filtered rows; duplicates are counted on the small output.
"""
import os
import shutil
import subprocess
import time

from pyspark.sql import functions as F

from .config import BK_ZONES, DRIVE_ROOT, HVFHV_COLUMNS, PLATFORMS, TLC_URL, WORK
from .manifest import Timer

PLATFORM_CODES = list(PLATFORMS)


# --- paths --------------------------------------------------------------------
def raw_local(ym):
    return os.path.join(WORK, "raw", f"fhvhv_tripdata_{ym}.parquet")


def raw_drive(ym):
    return os.path.join(DRIVE_ROOT, "raw", f"fhvhv_tripdata_{ym}.parquet")


def clean_local(ym):
    y, m = ym.split("-")
    return os.path.join(WORK, "clean", f"year={y}", f"month={m}")


def clean_drive(ym):
    y, m = ym.split("-")
    return os.path.join(DRIVE_ROOT, "clean", f"year={y}", f"month={m}")


# --- download -----------------------------------------------------------------
def _is_parquet(path):
    try:
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(-4, os.SEEK_END)
            tail = f.read(4)
        return head == b"PAR1" and tail == b"PAR1"
    except OSError:
        return False


def fetch_raw(ym, cache_to_drive=True, retries=5):
    """Return (local path, how) for the monthly file: 'local', 'drive' or 'download'."""
    local = raw_local(ym)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if _is_parquet(local):
        return local, "local"
    drive = raw_drive(ym)
    if _is_parquet(drive):
        shutil.copyfile(drive, local)
        return local, "drive"
    url = TLC_URL.format(ym=ym)
    for attempt in range(retries):
        r = subprocess.run(["wget", "-c", "-q", "-O", local, url])
        if r.returncode == 0 and _is_parquet(local):
            break
        time.sleep(15 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed for {ym}: {url}")
    if cache_to_drive:
        os.makedirs(os.path.dirname(drive), exist_ok=True)
        shutil.copyfile(local, drive)
    return local, "download"


# --- cleaning -----------------------------------------------------------------
def _select_and_cast(df):
    """Explicit column list with casts; add nulls for columns the file lacks."""
    present = set(df.columns)
    cols = []
    for name, dtype in HVFHV_COLUMNS:
        if name in present:
            cols.append(F.col(name).cast(dtype).alias(name))
        else:
            cols.append(F.lit(None).cast(dtype).alias(name))
    return df.select(*cols)


def _n(cond):
    return F.sum(F.when(cond, 1).otherwise(0))


def clean_month(spark, ym, write=True, copy_to_drive=True, cache_raw_to_drive=True):
    """Filter one month and (optionally) write clean/year=YYYY/month=MM. Returns stats dict."""
    year, month = int(ym[:4]), int(ym[5:7])
    stats = {"ym": ym}
    with Timer() as t_fetch:
        src, how = fetch_raw(ym, cache_to_drive=cache_raw_to_drive)
    stats["source"] = how
    stats["seconds_fetch"] = round(t_fetch.seconds, 1)
    stats["raw_bytes"] = os.path.getsize(src)

    raw = spark.read.parquet(src)
    stats["raw_columns"] = len(raw.columns)
    stats["raw_schema"] = {f.name: f.dataType.simpleString() for f in raw.schema.fields}
    df = _select_and_cast(raw)

    c_platform = F.col("hvfhs_license_num").isin(PLATFORM_CODES)
    c_zone = F.col("PULocationID").isin(BK_ZONES)
    c_pickup = F.col("pickup_datetime").isNotNull()
    c_month = (F.year("pickup_datetime") == year) & (F.month("pickup_datetime") == month)
    c_bk = c_platform & c_zone
    c_final = c_bk & c_pickup & c_month

    # pass 1: every count in one scan of the raw file
    with Timer() as t_stats:
        r = df.agg(
            F.count("*").alias("rows_in_file"),
            _n(c_platform).alias("rows_uber_lyft"),
            _n(c_bk).alias("rows_brooklyn"),
            _n(c_bk & ~c_pickup).alias("dropped_null_pickup"),
            _n(c_bk & c_pickup & ~c_month).alias("dropped_out_of_month"),
            _n(c_final).alias("rows_final"),
            _n(c_final & (F.col("hvfhs_license_num") == "HV0003")).alias("rows_final_uber"),
            _n(c_final & (F.col("hvfhs_license_num") == "HV0005")).alias("rows_final_lyft"),
            _n(c_final & (F.col("request_datetime") > F.col("pickup_datetime"))).alias("flag_request_after_pickup"),
            _n(c_final & (F.col("trip_time") <= 0)).alias("flag_trip_time_nonpositive"),
            _n(c_final & (F.col("trip_miles") < 0)).alias("flag_trip_miles_negative"),
        ).first().asDict()
    stats.update({k: int(v or 0) for k, v in r.items()})
    stats["seconds_stats"] = round(t_stats.seconds, 1)

    if write:
        out_local = clean_local(ym)
        # pass 2: filter and write
        with Timer() as t_write:
            shutil.rmtree(out_local, ignore_errors=True)
            df.filter(c_final).coalesce(4).write.mode("overwrite").parquet(out_local)
            stats["clean_bytes"] = sum(os.path.getsize(os.path.join(out_local, f))
                                       for f in os.listdir(out_local) if f.endswith(".parquet"))
        stats["seconds_write"] = round(t_write.seconds, 1)
        # pass 3 (small): exact-duplicate count on the written output, then copy to Drive
        with Timer() as t_post:
            out = spark.read.parquet(out_local)
            n_out = out.count()
            stats["rows_written"] = n_out
            stats["flag_exact_duplicates"] = n_out - out.dropDuplicates().count()
            if copy_to_drive:
                out_drive = clean_drive(ym)
                shutil.rmtree(out_drive, ignore_errors=True)
                shutil.copytree(out_local, out_drive)
        stats["seconds_dedup_copy"] = round(t_post.seconds, 1)
        if stats["rows_written"] != stats["rows_final"]:
            stats["warning"] = "rows_written != rows_final"
    return stats
