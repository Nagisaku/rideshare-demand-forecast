"""15-minute bins, the full zone x slot grid, and the local -> UTC table with DST flags.

All TLC timestamps are New York wall-clock time. We bin on wall-clock digits
(96 slots per calendar day, always) and keep an explicit small table that maps
each slot to UTC for the weather join.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from pyspark.sql import functions as F
from pyspark.sql import types as T

NY = ZoneInfo("America/New_York")
SLOT_SECONDS = 900


def bin_start_col(ts_col="pickup_datetime"):
    """Spark column: wall-clock 15-minute bin start (session timezone must be UTC)."""
    return F.timestamp_seconds(F.floor(F.unix_timestamp(F.col(ts_col)) / SLOT_SECONDS) * SLOT_SECONDS)


def slot_table(start="2024-01-01", end_exclusive="2026-01-01"):
    """One row per local 15-minute slot: bin_start, slot_of_day, ts_utc, dst_gap, dst_fold.

    bin_start is naive wall-clock time. ts_utc uses fold=0 (first occurrence) for the
    repeated autumn hour. dst_gap marks the nonexistent spring hour, dst_fold the repeated
    autumn hour.
    """
    rows = []
    t = datetime.fromisoformat(start)
    stop = datetime.fromisoformat(end_exclusive)
    while t < stop:
        aware = t.replace(tzinfo=NY, fold=0)
        # a nonexistent local time maps to a UTC that converts back to a different local time
        gap = aware.astimezone(ZoneInfo("UTC")).astimezone(NY).replace(tzinfo=None) != t
        fold = (not gap) and (t.replace(tzinfo=NY, fold=1).utcoffset() != aware.utcoffset())
        ts_utc = aware.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
        rows.append((t, t.hour * 4 + t.minute // 15, ts_utc, int(gap), int(fold)))
        t += timedelta(seconds=SLOT_SECONDS)
    return rows


SLOT_SCHEMA = T.StructType([
    T.StructField("bin_start", T.TimestampType(), False),
    T.StructField("slot_of_day", T.IntegerType(), False),
    T.StructField("ts_utc", T.TimestampType(), False),
    T.StructField("dst_gap", T.IntegerType(), False),
    T.StructField("dst_fold", T.IntegerType(), False),
])


def slot_df(spark, start="2024-01-01", end_exclusive="2026-01-01"):
    return spark.createDataFrame(slot_table(start, end_exclusive), SLOT_SCHEMA)


def zone_df(spark, zones):
    return spark.createDataFrame([(z,) for z in zones], T.StructType([T.StructField("zone_id", T.IntegerType(), False)]))


def expected_slots(start="2024-01-01", end_exclusive="2026-01-01"):
    d0 = datetime.fromisoformat(start)
    d1 = datetime.fromisoformat(end_exclusive)
    return (d1 - d0).days * 96
