"""Stage 5: one feature table for all three horizons, the per-horizon column lists,
and the 4-fold weekly split of 2024.

Every lag is "n_total k slots earlier" on the zero-filled wall-clock grid, so lag_k
is usable for horizon h only when k >= h. LAG_GAP records k for each lag-derived
column and feature_columns(h) keeps only the allowed ones; training code must take
its columns from feature_columns() and nowhere else.

Weather blocks (suffix -> hour joined, source):
  fc24  : target hour, hrrr_fcst24   (h = 96, the forecast issued 24 h earlier)
  an_t  : target hour, hrrr_analysis (h = 96 upper bound only: weather fully known)
  an_o1 : hour of the origin t - 15 min, hrrr_analysis (h = 1)
  an_o4 : hour of the origin t - 60 min, hrrr_analysis (h = 4)
Snowfall is not used: hrrr_fcst24 has no snowfall before 2024-12-06, so both versions
use is_snow = precipitation > 0 and temperature <= 1 C.
"""
import json
import os
import shutil
from datetime import date, timedelta

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

from .config import DRIVE_ROOT, WORK

HORIZONS = (1, 4, 96)
WEATHER_VARS = ["temperature_2m", "precipitation", "wind_speed_10m"]
SNOW_TEMP_C = 1.0
FOLD_START = date(2024, 1, 1)          # a Monday; week 0 = Jan 1-7 has no weekly lags
EXCLUDED_FOLD, TEST_FOLD = -2, -1

CALENDAR = ["slot_of_day", "dow", "month", "is_weekend", "is_holiday", "is_pre_holiday", "special_day"]
ZONE = ["zone_id"]
LAG_GAP = {
    "lag_1": 1, "lag_2": 2, "lag_3": 3, "lag_4": 4,
    "mean_l1_4": 1,             # mean of lags 1-4
    "mean_l4_15": 4,            # mean of lags 4-15 (the 12 slots ending at the h = 4 origin)
    "lag_96": 96, "lag_192": 192,
    "mean_d1_7": 96,            # same slot, previous 7 days
    "sum_l96_191": 96,          # the 24 h ending at the h = 96 origin
    "mean_l96_100": 96,         # same slot yesterday and the 4 slots before it
    "lag_672": 672,
    "mean_w1_4": 672, "std_w1_4": 672, "weeks_available": 672,   # same slot, previous 4 weeks
}
WEATHER_BLOCK = {1: "an_o1", 4: "an_o4", 96: "fc24"}


def weather_cols(suffix):
    cols = [f"{v}_{suffix}" for v in WEATHER_VARS] + [f"is_rain_{suffix}", f"is_snow_{suffix}"]
    return cols + (["precip_fc24_6h"] if suffix == "fc24" else [])


def feature_columns(h, weather="default"):
    """Columns a model for horizon h may use. weather: 'default' | 'none' | 'an_t' (h = 96 only)."""
    assert h in HORIZONS
    lags = [c for c, gap in LAG_GAP.items() if gap >= h]
    if weather == "none":
        wx = []
    elif weather == "default":
        wx = weather_cols(WEATHER_BLOCK[h])
    elif weather == "an_t":
        assert h == 96, "an_t is the h = 96 upper-bound experiment"
        wx = weather_cols("an_t")
    else:
        raise ValueError(weather)
    return ZONE + CALENDAR + lags + wx


# --- paths -------------------------------------------------------------------
def agg_path():
    return os.path.join(DRIVE_ROOT, "agg", "zone_15min")


def weather_path(version):
    return os.path.join(DRIVE_ROOT, "weather", f"{version}.parquet")


def features_local():
    return os.path.join(WORK, "features", "zone_15min")


def features_drive():
    return os.path.join(DRIVE_ROOT, "features", "zone_15min")


def splits_dir():
    return os.path.join(DRIVE_ROOT, "splits")


# --- calendar ----------------------------------------------------------------
def _nth_weekday(y, m, weekday, n):
    """n-th (1-based) given weekday (Mon=0) of a month; n = -1 for the last one."""
    if n > 0:
        d = date(y, m, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def federal_holidays(year):
    """US federal holidays by rule, plus the observed weekday when one falls on a weekend."""
    days = {
        date(year, 1, 1): "new_year", _nth_weekday(year, 1, 0, 3): "mlk_day",
        _nth_weekday(year, 2, 0, 3): "presidents_day", _nth_weekday(year, 5, 0, -1): "memorial_day",
        date(year, 6, 19): "juneteenth", date(year, 7, 4): "independence_day",
        _nth_weekday(year, 9, 0, 1): "labor_day", _nth_weekday(year, 10, 0, 2): "columbus_day",
        date(year, 11, 11): "veterans_day", _nth_weekday(year, 11, 3, 4): "thanksgiving",
        date(year, 12, 25): "christmas",
    }
    for d, name in list(days.items()):
        if d.weekday() == 5:
            days.setdefault(d - timedelta(days=1), name + "_observed")
        elif d.weekday() == 6:
            days.setdefault(d + timedelta(days=1), name + "_observed")
    return days


def local_events(year):
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    return {
        date(year, 10, 31): "halloween", _nth_weekday(year, 6, 6, -1): "pride",
        _nth_weekday(year, 11, 6, 1): "nyc_marathon", date(year, 12, 31): "nye",
        thanksgiving - timedelta(days=1): "thanksgiving_eve", date(year, 12, 24): "christmas_eve",
    }


def week_fold(d):
    """(week index from 2024-01-01, fold): 2024 weeks 1.. -> week % 4; week 0 excluded; 2025 -> test."""
    if d.year != 2024:
        return None, TEST_FOLD
    wk = (d - FOLD_START).days // 7
    return wk, (EXCLUDED_FOLD if wk == 0 else wk % 4)


def calendar_table(start=date(2024, 1, 1), end_exclusive=date(2026, 1, 1)):
    """One row per local date: day-level calendar features, day_type and fold."""
    hol, ev = {}, {}
    for y in range(start.year, end_exclusive.year + 1):
        hol.update(federal_holidays(y))
        ev.update(local_events(y))
    rows, d = [], start
    while d < end_exclusive:
        is_hol = d in hol
        pre = (d + timedelta(days=1)) in hol
        special = hol.get(d) or ev.get(d) or "none"
        day_type = "holiday" if is_hol else "event" if d in ev else "pre_holiday" if pre else "normal"
        wk, fold = week_fold(d)
        rows.append({"date": d, "dow": d.isoweekday(), "is_weekend": int(d.weekday() >= 5),
                     "is_holiday": int(is_hol), "is_pre_holiday": int(pre), "special_day": special,
                     "day_type": day_type, "week_2024": wk, "fold": fold})
        d += timedelta(days=1)
    out = pd.DataFrame(rows)
    out["week_2024"] = out["week_2024"].astype("Int64")
    return out


def split_rules(cal):
    """The 2024 week -> fold table plus the rules, as written to splits/split_rules.json."""
    c = cal[cal["date"].map(lambda d: d.year) == 2024]
    weeks = []
    for wk, g in c.groupby("week_2024"):
        weeks.append({"week": int(wk), "start": str(g["date"].min()), "end": str(g["date"].max()),
                      "days": len(g), "fold": int(g["fold"].iloc[0]),
                      "special_days": sorted(s for s in g["special_day"] if s != "none")})
    return {
        "scheme": "2024 split into Monday-Sunday weeks from 2024-01-01; week i -> fold i % 4; "
                  "week 0 (Jan 1-7) excluded because the 4-week lags are empty; 2025 is the test year (fold -1)",
        "fold_values": {"0-3": "2024 cross-validation folds", str(EXCLUDED_FOLD): "excluded (2024-01-01..07)",
                        str(TEST_FOLD): "2025 test"},
        "weeks": weeks,
    }


# --- Spark feature build -----------------------------------------------------
def read_agg(spark, zones=None):
    df = spark.read.parquet(agg_path())
    return df.filter(F.col("zone_id").isin(zones)) if zones else df


def read_weather(spark, version, zones=None):
    """pandas -> Spark: the 04 parquet stores nanosecond timestamps, which Spark cannot read directly."""
    pdf = pd.read_parquet(weather_path(version), columns=["zone_id", "ts_utc"] + WEATHER_VARS)
    if zones:
        pdf = pdf[pdf["zone_id"].isin(zones)]
    pdf["ts_utc"] = pdf["ts_utc"].astype("datetime64[us]")
    pdf["zone_id"] = pdf["zone_id"].astype("int32")
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    return spark.createDataFrame(pdf).withColumnRenamed("ts_utc", "hour_utc")


def _weather_block(wx, suffix, key):
    cols = [F.col(v).alias(f"{v}_{suffix}") for v in WEATHER_VARS]
    out = wx.select("zone_id", F.col("hour_utc").alias(key), *cols)
    p, t = F.col(f"precipitation_{suffix}"), F.col(f"temperature_2m_{suffix}")
    return (out.withColumn(f"is_rain_{suffix}", (p > 0).cast("int"))
               .withColumn(f"is_snow_{suffix}", ((p > 0) & (t <= SNOW_TEMP_C)).cast("int")))


def build_features(spark, agg, wx_an, wx_fc, cal_pdf):
    w = Window.partitionBy("zone_id").orderBy("bin_start")
    y = F.col("n_total")

    def frame(lo, hi):
        return w.rowsBetween(lo, hi)

    weekly = [F.lag(y, 672 * k).over(w) for k in range(1, 5)]
    daily7 = [F.lag(y, 96 * k).over(w) for k in range(1, 8)]
    df = agg.select(
        "zone_id", "bin_start", "slot_of_day", "ts_utc", "dst_gap", "dst_fold", "year", "month",
        y.alias("y"), "n_uber", "n_lyft",
        *[F.lag(y, k).over(w).alias(f"lag_{k}") for k in (1, 2, 3, 4)],
        F.avg(y).over(frame(-4, -1)).alias("mean_l1_4"),
        F.avg(y).over(frame(-15, -4)).alias("mean_l4_15"),
        F.lag(y, 96).over(w).alias("lag_96"),
        F.lag(y, 192).over(w).alias("lag_192"),
        (sum(daily7) / 7.0).alias("mean_d1_7"),
        F.sum(y).over(frame(-191, -96)).alias("sum_l96_191"),
        F.avg(y).over(frame(-100, -96)).alias("mean_l96_100"),
        F.array(*weekly).alias("_w"),
    )
    # early 2024 rows: frames shorter than their width are partial, so null them instead
    n_rows = F.row_number().over(w)
    df = (df.withColumn("_n", n_rows)
            .withColumn("mean_l1_4", F.when(F.col("_n") > 4, F.col("mean_l1_4")))
            .withColumn("mean_l4_15", F.when(F.col("_n") > 15, F.col("mean_l4_15")))
            .withColumn("sum_l96_191", F.when(F.col("_n") > 191, F.col("sum_l96_191")))
            .withColumn("mean_l96_100", F.when(F.col("_n") > 100, F.col("mean_l96_100"))))
    wk = F.filter("_w", lambda x: x.isNotNull())
    n = F.size(wk)
    mean = F.aggregate(wk, F.lit(0.0), lambda acc, x: acc + x) / n
    df = (df.withColumn("lag_672", F.col("_w")[0])
            .withColumn("weeks_available", n)
            .withColumn("mean_w1_4", F.when(n > 0, mean))
            .withColumn("std_w1_4", F.when(n > 1, F.sqrt(
                F.aggregate(wk, F.lit(0.0), lambda acc, x: acc + (x - mean) * (x - mean)) / (n - 1))))
            .drop("_w", "_n"))

    # calendar (by local date of the target slot)
    cal = spark.createDataFrame(cal_pdf.drop(columns=["week_2024"]))
    df = df.withColumn("date", F.to_date("bin_start")).join(F.broadcast(cal), "date", "left")

    # weather
    df = (df.withColumn("t_hour", F.date_trunc("hour", "ts_utc"))
            .withColumn("o1_hour", F.date_trunc("hour", F.col("ts_utc") - F.expr("INTERVAL 15 MINUTES")))
            .withColumn("o4_hour", F.date_trunc("hour", F.col("ts_utc") - F.expr("INTERVAL 60 MINUTES"))))
    fc = _weather_block(wx_fc, "fc24", "t_hour")
    p6 = Window.partitionBy("zone_id").orderBy("t_hour").rowsBetween(-5, 0)
    fc = fc.withColumn("precip_fc24_6h", F.when(F.count("precipitation_fc24").over(p6) == 6,
                                                F.sum("precipitation_fc24").over(p6)))
    df = (df.join(fc, ["zone_id", "t_hour"], "left")
            .join(_weather_block(wx_an, "an_t", "t_hour"), ["zone_id", "t_hour"], "left")
            .join(_weather_block(wx_an, "an_o1", "o1_hour"), ["zone_id", "o1_hour"], "left")
            .join(_weather_block(wx_an, "an_o4", "o4_hour"), ["zone_id", "o4_hour"], "left")
            .drop("t_hour", "o1_hour", "o4_hour"))

    keys = ["zone_id", "bin_start", "date", "ts_utc", "year", "fold", "day_type", "dst_gap", "dst_fold",
            "y", "n_uber", "n_lyft"]
    feats = [c for c in CALENDAR + list(LAG_GAP) if c not in keys]
    wx = [c for s in ("fc24", "an_t", "an_o1", "an_o4") for c in weather_cols(s)]
    return df.select(*keys, *feats, *wx)


# --- checks ------------------------------------------------------------------
def check_lags(df, zone=None):
    """Recompute lag_1, lag_4, lag_96, lag_672 by a self-join on wall-clock time; count mismatches."""
    base = df if zone is None else df.filter(F.col("zone_id") == zone)
    src = base.select("zone_id", F.col("bin_start").alias("src_start"), F.col("y").alias("src_y"))
    out = {}
    for name, minutes in (("lag_1", 15), ("lag_4", 60), ("lag_96", 1440), ("lag_672", 10080)):
        j = (base.select("zone_id", "bin_start", name)
                 .withColumn("src_start", F.col("bin_start") - F.expr(f"INTERVAL {minutes} MINUTES"))
                 .join(src, ["zone_id", "src_start"], "left"))
        out[name] = {
            "compared": j.filter(F.col(name).isNotNull()).count(),
            "mismatch": j.filter(F.col(name).isNotNull() & (F.col(name) != F.col("src_y"))).count(),
            "missing_source_but_lag_set": j.filter(F.col(name).isNotNull() & F.col("src_y").isNull()).count(),
        }
    return out


def check_features(df):
    n = df.count()
    dup = df.groupBy("zone_id", "bin_start").count().filter("count > 1").count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
    by_fold = {str(r["fold"]): r["count"] for r in df.groupBy("fold").count().collect()}
    by_day_type = {r["day_type"]: r["count"] for r in df.groupBy("day_type").count().collect()}
    usable = df.filter(F.col("fold") != EXCLUDED_FOLD)
    wx = [c for s in ("fc24", "an_t", "an_o1", "an_o4") for c in weather_cols(s)]
    u_nulls = usable.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in list(LAG_GAP) + wx]).first().asDict()
    return {"rows": n, "duplicate_keys": dup, "columns": len(df.columns), "rows_by_fold": by_fold,
            "rows_by_day_type": by_day_type, "nulls": {k: v for k, v in nulls.items() if v},
            # expected: only std_w1_4 for 2024-01-08..14 (one week of history) and the fc24 gaps
            "nulls_outside_excluded_week": {k: v for k, v in u_nulls.items() if v}}


def leakage_audit():
    """Static check of the column lists: every lag-derived column used at horizon h has gap >= h."""
    out = {}
    for h in HORIZONS:
        cols = feature_columns(h)
        bad = [c for c in cols if c in LAG_GAP and LAG_GAP[c] < h]
        wx_bad = [c for c in cols for s in ("an_t", "an_o1", "an_o4", "fc24")
                  if c in weather_cols(s) and s != WEATHER_BLOCK[h]]
        out[h] = {"n_columns": len(cols), "bad_lags": bad, "foreign_weather": wx_bad}
    return out


# --- write -------------------------------------------------------------------
def write_features(df, copy_to_drive=True):
    local = features_local()
    shutil.rmtree(local, ignore_errors=True)
    (df.repartition("year").sortWithinPartitions("zone_id", "bin_start")
       .write.mode("overwrite").partitionBy("year").parquet(local))
    if copy_to_drive:
        shutil.rmtree(features_drive(), ignore_errors=True)
        shutil.copytree(local, features_drive())
    return local


def write_splits(cal):
    os.makedirs(splits_dir(), exist_ok=True)
    rules = split_rules(cal)
    with open(os.path.join(splits_dir(), "split_rules.json"), "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=1, ensure_ascii=False)
    cal.to_csv(os.path.join(splits_dir(), "calendar_2024_2025.csv"), index=False)
    return rules
