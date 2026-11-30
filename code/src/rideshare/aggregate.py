"""Stage 3: zone x 15-minute counts with zero-filled grid and DST flags."""
import os
import shutil

from pyspark.sql import functions as F

from .config import BK_ZONES, DRIVE_ROOT, WORK
from .timeutil import bin_start_col, expected_slots, slot_df, zone_df


def clean_root():
    return os.path.join(DRIVE_ROOT, "clean")


def agg_drive():
    return os.path.join(DRIVE_ROOT, "agg", "zone_15min")


def agg_local():
    return os.path.join(WORK, "agg", "zone_15min")


def read_clean(spark, months=None):
    """Read clean/ with partition discovery; optionally restrict to a list of 'YYYY-MM'."""
    df = spark.read.option("basePath", clean_root()).parquet(clean_root())
    if months:
        pairs = [(int(ym[:4]), int(ym[5:7])) for ym in months]
        cond = None
        for y, m in pairs:
            c = (F.col("year") == y) & (F.col("month") == m)
            cond = c if cond is None else (cond | c)
        df = df.filter(cond)
    return df


def build_counts(spark, months=None, start="2024-01-01", end_exclusive="2026-01-01"):
    """Return the zero-filled zone x slot DataFrame for the given slot range."""
    trips = read_clean(spark, months)
    counts = (trips
              .select(F.col("PULocationID").alias("zone_id"), bin_start_col().alias("bin_start"),
                      F.col("hvfhs_license_num").alias("lic"))
              .groupBy("zone_id", "bin_start")
              .agg(F.count("*").alias("n_total"),
                   F.sum(F.when(F.col("lic") == "HV0003", 1).otherwise(0)).alias("n_uber"),
                   F.sum(F.when(F.col("lic") == "HV0005", 1).otherwise(0)).alias("n_lyft")))
    grid = zone_df(spark, BK_ZONES).crossJoin(slot_df(spark, start, end_exclusive))
    out = (grid.join(counts, ["zone_id", "bin_start"], "left")
           .fillna({"n_total": 0, "n_uber": 0, "n_lyft": 0})
           .withColumn("year", F.year("bin_start"))
           .withColumn("month", F.month("bin_start"))
           .select("zone_id", "bin_start", "slot_of_day", "ts_utc", "dst_gap", "dst_fold",
                   "n_total", "n_uber", "n_lyft", "year", "month"))
    return out, trips


def write_counts(df, copy_to_drive=True):
    local = agg_local()
    shutil.rmtree(local, ignore_errors=True)
    (df.repartition("year").sortWithinPartitions("zone_id", "bin_start")
       .write.mode("overwrite").partitionBy("year").parquet(local))
    if copy_to_drive:
        shutil.rmtree(agg_drive(), ignore_errors=True)
        shutil.copytree(local, agg_drive())
    return local


def check_counts(df, trips, start="2024-01-01", end_exclusive="2026-01-01"):
    """Sanity checks: row count, one row per zone-slot, totals match trips."""
    n_rows = df.count()
    n_expected = 61 * expected_slots(start, end_exclusive)
    dup = df.groupBy("zone_id", "bin_start").count().filter("count > 1").count()
    total_grid = df.agg(F.sum("n_total")).first()[0]
    total_trips = trips.count()
    per_day = (df.groupBy("zone_id", F.to_date("bin_start").alias("d")).count()
                 .agg(F.min("count"), F.max("count")).first())
    return {
        "rows": n_rows, "rows_expected": n_expected, "rows_ok": n_rows == n_expected,
        "duplicate_keys": dup, "sum_n_total": total_grid, "trips": total_trips,
        "totals_match": total_grid == total_trips,
        "slots_per_zone_day_min": per_day[0], "slots_per_zone_day_max": per_day[1],
    }
