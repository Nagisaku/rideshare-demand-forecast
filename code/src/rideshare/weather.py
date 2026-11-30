"""Stage 4: zone x hour HRRR weather from Open-Meteo, two versions.

hrrr_analysis : Historical Forecast API -- archived near-analysis (first hours of each run)
hrrr_fcst24   : Previous Runs API, *_previous_day1 -- the value forecast 24 h earlier

Both use the same 61 representative points, the same UTC range and the same output
columns. Missing values are kept as NaN and counted; nothing is imputed here.
Measured Oct 2026: hrrr_fcst24 has no values for 2024-01-01 05Z .. 2024-01-19 17Z and
2025-09-08 19Z .. 2025-09-09 11Z (462 h), and snowfall_previous_day1 only starts
2024-12-06 18Z, so features use a derived is_snow (precip > 0 and temp <= 1 C).
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from .config import DRIVE_ROOT

VARIABLES = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]
START_UTC = datetime(2024, 1, 1, 5, tzinfo=timezone.utc)        # 2024-01-01 00:00 New York
END_UTC = datetime(2026, 1, 1, 5, tzinfo=timezone.utc)          # exclusive
HOURS = int((END_UTC - START_UTC).total_seconds() // 3600)      # 17,544

VERSIONS = {
    "hrrr_analysis": {"url": "https://historical-forecast-api.open-meteo.com/v1/forecast", "suffix": ""},
    "hrrr_fcst24": {"url": "https://previous-runs-api.open-meteo.com/v1/forecast", "suffix": "_previous_day1"},
}
BATCH = 6                                                        # zones per request


def points_path():
    return os.path.join(DRIVE_ROOT, "code", "notebooks", "04_weather_hrrr", "brooklyn_zone_points.csv")


def out_path(version):
    return os.path.join(DRIVE_ROOT, "weather", f"{version}.parquet")


def cache_dir(version):
    d = os.path.join(DRIVE_ROOT, "weather", "_responses", version)
    os.makedirs(d, exist_ok=True)
    return d


def load_points():
    pts = pd.read_csv(points_path())
    assert len(pts) == 61 and pts["zone_id"].is_unique
    return pts.sort_values("zone_id").reset_index(drop=True)


def _request_url(version, batch):
    v = VERSIONS[version]
    params = {
        "latitude": ",".join(str(x) for x in batch["latitude"]),
        "longitude": ",".join(str(x) for x in batch["longitude"]),
        "start_date": "2024-01-01", "end_date": "2026-01-01",
        "hourly": ",".join(x + v["suffix"] for x in VARIABLES),
        "models": "gfs_hrrr", "timezone": "UTC", "timeformat": "unixtime",
        "cell_selection": "nearest", "elevation": ",".join("nan" for _ in range(len(batch))),
    }
    return v["url"] + "?" + urllib.parse.urlencode(params)


def fetch_batch(version, batch, tries=10, log=print):
    """One request for up to BATCH zones; the raw JSON is cached on Drive so reruns skip it."""
    path = os.path.join(cache_dir(version), f"zones_{int(batch['zone_id'].iloc[0])}.json")
    url = _request_url(version, batch)
    for attempt in range(tries):
        try:
            if not os.path.exists(path):
                body = urllib.request.urlopen(url, timeout=180).read()
                with open(path + ".tmp", "wb") as f:
                    f.write(body)
                os.replace(path + ".tmp", path)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            data = data if isinstance(data, list) else [data]
            assert len(data) == len(batch), f"{len(data)} responses for {len(batch)} points"
            return data
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            wait = 60 if getattr(e, "code", None) == 429 else 5 * (attempt + 1)
            log(f"  retry zones_{int(batch['zone_id'].iloc[0])} ({attempt + 1}/{tries}): {str(e)[:120]}; sleep {wait}s")
            if attempt == tries - 1:
                raise
            time.sleep(wait)


def fetch_version(version, log=print):
    """Return the zone x hour DataFrame for one version (all 61 zones, 17,544 hours each)."""
    pts = load_points()
    suffix = VERSIONS[version]["suffix"]
    t0, t1 = int(START_UTC.timestamp()), int(END_UTC.timestamp())
    frames = []
    for i in range(0, len(pts), BATCH):
        batch = pts.iloc[i:i + BATCH]
        for (_, z), d in zip(batch.iterrows(), fetch_batch(version, batch, log=log)):
            h = pd.DataFrame(d["hourly"])
            h = h[(h["time"] >= t0) & (h["time"] < t1)]
            f = pd.DataFrame({
                "zone_id": int(z["zone_id"]),
                "ts_utc": pd.to_datetime(h["time"], unit="s"),            # naive UTC
                **{v: h[v + suffix].astype("float64") for v in VARIABLES},
            })
            f["grid_lat"], f["grid_lon"] = d["latitude"], d["longitude"]
            frames.append(f)
        log(f"  {version}: {min(i + BATCH, len(pts))}/{len(pts)} zones")
        time.sleep(1)
    out = pd.concat(frames, ignore_index=True)
    out["zone_id"] = out["zone_id"].astype("int32")
    out["version"] = version
    return out.sort_values(["zone_id", "ts_utc"]).reset_index(drop=True)


def check_version(df):
    """Shape and completeness checks; missing values are reported, not asserted away."""
    hours = df.groupby("zone_id")["ts_utc"].agg(["count", "min", "max", "nunique"])
    expected_index = pd.date_range(START_UTC.replace(tzinfo=None), periods=HOURS, freq="h")
    one = df[df["zone_id"] == df["zone_id"].iloc[0]]["ts_utc"].reset_index(drop=True)
    missing = {v: int(df[v].isna().sum()) for v in VARIABLES}
    first_valid = {v: str(df.loc[df[v].notna(), "ts_utc"].min()) for v in VARIABLES}
    return {
        "rows": len(df), "rows_expected": 61 * HOURS, "zones": int(df["zone_id"].nunique()),
        "hours_per_zone_min": int(hours["count"].min()), "hours_per_zone_max": int(hours["count"].max()),
        "hours_unique_ok": bool((hours["nunique"] == HOURS).all()),
        "time_index_ok": bool(one.equals(pd.Series(expected_index, name="ts_utc"))),
        "grid_cells": int(df[["grid_lat", "grid_lon"]].drop_duplicates().shape[0]),
        "missing": missing, "first_valid": first_valid,
        "sums": {v: round(float(df[v].sum()), 1) for v in VARIABLES},
        "hours_precip_gt0": int((df["precipitation"] > 0).sum()),
        "hours_snow_gt0": int((df["snowfall"] > 0).sum()),
    }


def missing_runs(df, var="temperature_2m"):
    """Contiguous UTC hour ranges where `var` is missing (taken from the first zone)."""
    z = df[df["zone_id"] == df["zone_id"].iloc[0]].set_index("ts_utc")[var]
    gaps = z[z.isna()].index
    runs, start, prev = [], None, None
    for t in gaps:
        if start is None:
            start = prev = t
        elif t - prev == pd.Timedelta(hours=1):
            prev = t
        else:
            runs.append((start, prev)); start = prev = t
    if start is not None:
        runs.append((start, prev))
    return [{"from_utc": str(a), "to_utc": str(b), "hours": int((b - a) / pd.Timedelta(hours=1)) + 1} for a, b in runs]


def compare_versions(an, fc):
    """Correlation and mean difference between the two versions on hours where both exist."""
    m = an.merge(fc, on=["zone_id", "ts_utc"], suffixes=("_an", "_fc24"))
    out = {"rows_both": len(m)}
    for v in VARIABLES:
        a, b = m[v + "_an"], m[v + "_fc24"]
        ok = a.notna() & b.notna()
        out[v] = {"n": int(ok.sum()), "corr": round(float(a[ok].corr(b[ok])), 4) if ok.sum() > 1 else None,
                  "mean_an": round(float(a[ok].mean()), 3), "mean_fc24": round(float(b[ok].mean()), 3),
                  "mae": round(float((a[ok] - b[ok]).abs().mean()), 3)}
    wet_a, wet_b = m["precipitation_an"] > 0, m["precipitation_fc24"] > 0
    ok = m["precipitation_an"].notna() & m["precipitation_fc24"].notna()
    out["rain_hour_agreement"] = round(float((wet_a[ok] == wet_b[ok]).mean()), 4)
    return out


def write_version(df, version):
    path = out_path(version)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path
