"""Live inference with the lag-free model (notebook 13, serve_export/model_nolag/).

The model needs only zone, calendar and a precipitation forecast, so it can score any date. This module
loads it, fetches hourly precipitation for one zone and day from Open-Meteo (forecast API for recent and
future dates, ERA5 archive for older ones), builds the 96 feature rows of a day exactly as the training
table did (precipitation at the target hour, rain flag, 6-hour sum ending at the target hour) and predicts.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from calendar_rules import day_features

NY = ZoneInfo("America/New_York")
MODEL_DIR = Path(os.environ.get("STATIC_DIR", "/data/export")) / "model_nolag"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_DAYS = 16          # Open-Meteo forecast horizon
ARCHIVE_AFTER = 7           # dates older than this many days come from the ERA5 archive


def now_ny() -> datetime:
    return datetime.now(NY)


def load_model():
    """(fitted HistGradientBoostingRegressor, params.json) or (None, None) when the export has no model yet."""
    p = MODEL_DIR / "model.joblib"
    if not p.exists():
        return None, None
    with open(MODEL_DIR / "params.json", encoding="utf-8") as f:
        info = json.load(f)
    return joblib.load(p), info


def weather_source_for(d: date) -> str | None:
    """'forecast' | 'archive' | None (beyond the forecast horizon)."""
    today = now_ny().date()
    if d > today + timedelta(days=FORECAST_DAYS):
        return None
    return "archive" if d < today - timedelta(days=ARCHIVE_AFTER) else "forecast"


def fetch_hourly_weather(lat: float, lon: float, d: date) -> pd.DataFrame | None:
    """Hourly precipitation (mm) and temperature (°C) in New York local time for d-1 and d, or None."""
    src = weather_source_for(d)
    if src is None:
        return None
    params = {"latitude": round(lat, 4), "longitude": round(lon, 4), "hourly": "precipitation,temperature_2m",
              "timezone": "America/New_York", "start_date": str(d - timedelta(days=1)), "end_date": str(d)}
    url = (FORECAST_URL if src == "forecast" else ARCHIVE_URL) + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=20) as r:
        body = json.loads(r.read().decode())
    h = body.get("hourly", {})
    df = pd.DataFrame({"time": pd.to_datetime(h.get("time", [])), "precipitation": h.get("precipitation", []),
                       "temperature_2m": h.get("temperature_2m", [])})
    df.attrs["source"] = src
    df.attrs["url"] = url
    return df


def hourly_from_custom(d: date, precip_mm_h: float, precip_6h_mm: float) -> pd.DataFrame:
    """A flat hourly series: every hour of d-1 and d gets precip_mm_h, except that the 6-hour sum is forced to precip_6h_mm."""
    times = pd.date_range(datetime(d.year, d.month, d.day) - timedelta(days=1), periods=48, freq="h")
    df = pd.DataFrame({"time": times, "precipitation": float(precip_mm_h), "temperature_2m": np.nan})
    df.attrs["source"] = "custom"
    df.attrs["precip_6h"] = float(precip_6h_mm)
    return df


def day_frame(info: dict, zone_id: int, d: date, hourly: pd.DataFrame | None) -> pd.DataFrame:
    """The 96 feature rows of one zone-day in the model's column order (categoricals with the training categories)."""
    cal = day_features(d)
    slots = np.arange(96)
    df = pd.DataFrame({"zone_id": zone_id, "slot_of_day": slots, "dow": cal["dow"], "month": cal["month"],
                       "is_weekend": cal["is_weekend"], "is_holiday": cal["is_holiday"], "is_pre_holiday": cal["is_pre_holiday"],
                       "special_day": cal["special_day"]})
    hours = slots // 4
    if hourly is None or hourly.empty:
        p = np.full(96, np.nan)
        p6 = np.full(96, np.nan)
    else:
        s = hourly.set_index("time")["precipitation"].astype("float64")
        day0 = pd.Timestamp(d)
        p = np.array([s.get(day0 + pd.Timedelta(hours=int(h)), np.nan) for h in hours])
        if "precip_6h" in hourly.attrs:
            p6 = np.full(96, hourly.attrs["precip_6h"])
        else:
            p6 = np.array([s.reindex(pd.date_range(day0 + pd.Timedelta(hours=int(h) - 5), periods=6, freq="h")).sum(min_count=6) for h in hours])
    df["precipitation_fc24"] = p
    df["is_rain_fc24"] = np.where(np.isnan(p), np.nan, (p > 0).astype(float))
    df["precip_fc24_6h"] = p6
    cats = info.get("categorical", {})
    df["zone_id"] = pd.Categorical(df["zone_id"].astype(int), categories=cats.get("zone_id"))
    df["special_day"] = pd.Categorical(df["special_day"], categories=cats.get("special_day"))
    for c in df.columns:
        if c not in ("zone_id", "special_day"):
            df[c] = df[c].astype("float32")
    return df[info["features"]]


def predict_day(model, info: dict, zone_id: int, d: date, hourly: pd.DataFrame | None) -> pd.DataFrame:
    """slot, bin_start (naive local), precipitation, precip_6h, pred for the 96 slots of d."""
    X = day_frame(info, zone_id, d, hourly)
    pred = np.asarray(model.predict(X), dtype="float64")
    day0 = pd.Timestamp(d)
    return pd.DataFrame({"slot": np.arange(96), "bin_start": day0 + pd.to_timedelta(np.arange(96) * 15, unit="m"),
                         "precipitation": X["precipitation_fc24"].astype("float64").to_numpy(),
                         "precip_6h": X["precip_fc24_6h"].astype("float64").to_numpy(), "pred": pred})


def comparable_2025_day(d: date, first: date, last: date) -> date:
    """The 2025 date closest to d's calendar position with the same weekday (for a reference curve of actual counts)."""
    try:
        c = d.replace(year=2025)
    except ValueError:                      # 29 February
        c = date(2025, 2, 28)
    shift = (d.weekday() - c.weekday()) % 7
    if shift > 3:
        shift -= 7
    c += timedelta(days=shift)
    return min(max(c, first), last)
