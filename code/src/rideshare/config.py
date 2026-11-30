"""Project-wide constants: paths, months, Brooklyn zones, TLC schema."""
from pyspark.sql import types as T

# --- storage -----------------------------------------------------------------
import os

OWNER_ROOT = "/content/drive/MyDrive/NYUGeneral/CSGY6513/GroupProject/ProjectShared"   # tw3282's own Drive
MARKER = os.path.join("code", "src", "rideshare", "config.py")                            # proves a folder is ProjectShared


def find_drive_root(base="/content/drive/MyDrive", max_depth=4):
    """Locate the shared ProjectShared folder for whoever mounted the Drive.

    Order: RIDESHARE_ROOT env var -> the owner's path -> MyDrive/ProjectShared ->
    walk MyDrive (depth <= max_depth) for a ProjectShared folder containing the marker.
    Teammates only need a shortcut to the shared folder anywhere in their My Drive.
    """
    env = os.environ.get("RIDESHARE_ROOT")
    if env and os.path.isfile(os.path.join(env, MARKER)):
        return env
    for cand in (OWNER_ROOT, os.path.join(base, "ProjectShared")):
        if os.path.isfile(os.path.join(cand, MARKER)):
            return cand
    if os.path.isdir(base):
        for dirpath, dirnames, _ in os.walk(base):
            depth = dirpath[len(base):].count(os.sep)
            if "ProjectShared" in dirnames and os.path.isfile(os.path.join(dirpath, "ProjectShared", MARKER)):
                return os.path.join(dirpath, "ProjectShared")
            if depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
    raise FileNotFoundError("ProjectShared not found under " + base +
                            "; add a shortcut to the shared folder in your My Drive, or set RIDESHARE_ROOT")


DRIVE_ROOT = find_drive_root() if os.path.isdir("/content/drive") else OWNER_ROOT
WORK = "/content/work"                             # fast local disk on the Colab VM

SUBDIRS = ["raw", "clean", "agg/zone_15min", "weather", "features", "splits",
           "models", "metrics", "manifests", "bench", "logs"]

# --- time range --------------------------------------------------------------
YEARS = (2024, 2025)
MONTHS = [f"{y}-{m:02d}" for y in YEARS for m in range(1, 13)]      # 24 months

# --- source files -------------------------------------------------------------
TLC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{ym}.parquet"

# --- platforms and zones ------------------------------------------------------
PLATFORMS = {"HV0003": "uber", "HV0005": "lyft"}
BK_ZONES = [11, 14, 17, 21, 22, 25, 26, 29, 33, 34, 35, 36, 37, 39, 40, 49, 52, 54, 55, 61,
            62, 63, 65, 66, 67, 71, 72, 76, 77, 80, 85, 89, 91, 97, 106, 108, 111, 112, 123,
            133, 149, 150, 154, 155, 165, 177, 178, 181, 188, 189, 190, 195, 210, 217, 222,
            225, 227, 228, 255, 256, 257]
assert len(BK_ZONES) == 61 and len(set(BK_ZONES)) == 61

# --- HVFHV schema (TLC data dictionary, Mar. 2025) ---------------------------
# Explicit column list and target types. Files missing a column (e.g. 2024 files
# have no cbd_congestion_fee) get a null column of the same type.
HVFHV_COLUMNS = [
    ("hvfhs_license_num", T.StringType()),
    ("dispatching_base_num", T.StringType()),
    ("originating_base_num", T.StringType()),
    ("request_datetime", T.TimestampType()),
    ("on_scene_datetime", T.TimestampType()),
    ("pickup_datetime", T.TimestampType()),
    ("dropoff_datetime", T.TimestampType()),
    ("PULocationID", T.IntegerType()),
    ("DOLocationID", T.IntegerType()),
    ("trip_miles", T.DoubleType()),
    ("trip_time", T.LongType()),
    ("base_passenger_fare", T.DoubleType()),
    ("tolls", T.DoubleType()),
    ("bcf", T.DoubleType()),
    ("sales_tax", T.DoubleType()),
    ("congestion_surcharge", T.DoubleType()),
    ("airport_fee", T.DoubleType()),
    ("tips", T.DoubleType()),
    ("driver_pay", T.DoubleType()),
    ("shared_request_flag", T.StringType()),
    ("shared_match_flag", T.StringType()),
    ("access_a_ride_flag", T.StringType()),
    ("wav_request_flag", T.StringType()),
    ("wav_match_flag", T.StringType()),
    ("cbd_congestion_fee", T.DoubleType()),   # present from 2025-01
]

# --- expected numbers used as checks (measured Oct 2026) ---------------------
EXPECTED = {
    "2025-01_brooklyn_rows": 5_458_874,
    "2025-01_parquet_mb": 183,
    "brooklyn_total_2024": 63_172_438,
    "brooklyn_total_2025": 65_312_344,
    "grid_rows_total": 4_280_736,
}

# hrrr_analysis, from the locally verified brooklyn_hrrr_zone_hour_2024_2025.csv (Oct 23 2026)
EXPECTED_WEATHER = {
    "rows": 1_070_184,
    "grid_cells": 23,
    "sums": {"temperature_2m": 14_114_111.3, "precipitation": 116_291.6,
             "snowfall": 4_349.9, "wind_speed_10m": 13_732_412.3},
    "hours_precip_gt0": 52_084,
    "hours_snow_gt0": 9_009,
    "fcst24_missing_hours_per_zone": 462,     # measured on zone 11 for temp/precip/wind
}
