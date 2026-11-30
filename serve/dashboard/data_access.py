"""Single data layer for the dashboard.

Every page calls get_backend() and uses the Backend methods only, so the pages do not
know whether the numbers come from MongoDB (DATA_SOURCE=mongo, the default) or from the
09a export files on disk (DATA_SOURCE=static, STATIC_DIR=/data/export). Both backends
return the same pandas structures:

  zones()                         zone_id, zone, latitude, longitude, n_total_2024, n_total_2025
  main_model()                    models/main_model.json as a dict
  date_range()                    (first, last) prediction date (datetime.date)
  day_predictions(date, horizon)  one row per zone: zone_id, y_true (list[96]), pred (dict model -> list[96])
  zone_predictions(zone, d0, d1)  one row per (date, horizon): date, horizon, y_true, pred
  zone_counts(zone, d0, d1)       one row per date: date, n_total, n_uber, n_lyft, day_total
  zone_weather(zone, d0, d1)      one row per (date, source): date, source, temperature_2m, precipitation, is_rain, is_snow
  metrics()                       model, horizon, weather_source, split, group_type, group_value, mae, rmse, n_rows, file
  calendar()                      date, dow, is_weekend, is_holiday, is_pre_holiday, special_day, day_type
  bench()                         bench_file plus the csv columns
  health()                        Health(source, ok, detail, collections)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

STATIC_DIR = Path(os.environ.get("STATIC_DIR", "/data/export"))
BASELINES = ["persistence", "seasonal_naive", "four_week_avg"]
HORIZON_LABEL = {1: "15 min ahead", 4: "1 hour ahead", 96: "1 day ahead"}
MODEL_LABEL = {
    "persistence": "Persistence (same slot yesterday)",
    "seasonal_naive": "Seasonal naive (same slot last week)",
    "four_week_avg": "Four-week average",
    "hgb": "HGB round 1", "hgb2": "HGB round 2", "rf": "Random forest (sklearn)",
    "mllib_gbt": "Spark MLlib GBT", "mllib_rf": "Spark MLlib RF",
}
WEATHER_LABEL = {
    "none": "no weather", "fc24": "forecast issued 24 h earlier", "fc24p": "precipitation forecast only",
    "an_t": "analysis at target hour (upper bound)", "an_o1": "analysis at origin (15 min)", "an_o4": "analysis at origin (1 h)",
}


def pred_name(model: str, weather_source: str) -> str:
    """metrics (model, weather_source) -> prediction column / pred key name."""
    return model if model in BASELINES else f"{model}_{weather_source}"


def label(name: str) -> str:
    """Prediction key -> human label, e.g. hgb2_fc24p -> 'HGB round 2 · precipitation forecast only'."""
    if name in MODEL_LABEL:
        return MODEL_LABEL[name]
    for m in sorted(MODEL_LABEL, key=len, reverse=True):
        if name.startswith(m + "_"):
            return f"{MODEL_LABEL[m]} · {WEATHER_LABEL.get(name[len(m) + 1:], name[len(m) + 1:])}"
    return name


def slot_label(slot: int) -> str:
    return f"{slot // 4:02d}:{(slot % 4) * 15:02d}"


def to_utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def expand_slots(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Rows with y_true / pred arrays -> long frame: keys..., bin_start, slot, y_true, <one column per model>."""
    out = []
    for r in rows.itertuples(index=False):
        d = pd.Timestamp(getattr(r, "date"))
        n = len(r.y_true)
        f = pd.DataFrame({k: getattr(r, k) for k in keys} | {
            "bin_start": d + pd.to_timedelta(np.arange(n) * 15, unit="m"), "slot": np.arange(n),
            "y_true": np.asarray(r.y_true, dtype="float64")})
        for m, v in (r.pred or {}).items():
            f[m] = np.asarray(v, dtype="float64") if v is not None else np.nan
        out.append(f)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


@dataclass
class Health:
    source: str
    ok: bool
    detail: str
    collections: dict[str, int]


# --- MongoDB ---------------------------------------------------------------------
class MongoBackend:
    source = "mongo"

    def __init__(self, uri: str):
        from pymongo import MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        self.db = self.client.get_default_database()

    def health(self) -> Health:
        try:
            self.client.admin.command("ping")
            names = sorted(self.db.list_collection_names())
            return Health(self.source, True, f"connected to {self.db.name}", {n: self.db[n].estimated_document_count() for n in names})
        except Exception as e:  # noqa: BLE001
            return Health(self.source, False, str(e), {})

    def zones(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.db.zones.find({}, {"_id": 0}))).sort_values("zone_id").reset_index(drop=True)

    def main_model(self) -> dict:
        doc = self.db.main_model.find_one({"_id": "main"}) or {}
        doc.pop("_id", None)
        return doc

    def date_range(self):
        first = self.db.predictions_2025.find_one({}, {"date": 1}, sort=[("date", 1)])
        last = self.db.predictions_2025.find_one({}, {"date": 1}, sort=[("date", -1)])
        return (first["date"].date(), last["date"].date()) if first and last else (date(2025, 1, 1), date(2025, 12, 31))

    def day_predictions(self, d: date, horizon: int) -> pd.DataFrame:
        cur = self.db.predictions_2025.find({"horizon": horizon, "date": to_utc(d)}, {"_id": 0, "zone_id": 1, "y_true": 1, "pred": 1})
        df = pd.DataFrame(list(cur))
        return df.sort_values("zone_id").reset_index(drop=True) if len(df) else df

    def zone_predictions(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        cur = self.db.predictions_2025.find({"zone_id": zone_id, "date": {"$gte": to_utc(d0), "$lte": to_utc(d1)}},
                                            {"_id": 0, "date": 1, "horizon": 1, "y_true": 1, "pred": 1})
        df = pd.DataFrame(list(cur))
        if len(df):
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df = df.sort_values(["horizon", "date"]).reset_index(drop=True)
        return df

    def zone_counts(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        cur = self.db.counts_15min.find({"zone_id": zone_id, "date": {"$gte": to_utc(d0), "$lte": to_utc(d1)}},
                                        {"_id": 0, "date": 1, "n_total": 1, "n_uber": 1, "n_lyft": 1, "day_total": 1})
        df = pd.DataFrame(list(cur))
        if len(df):
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        return df

    def zone_weather(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        cur = self.db.weather_hourly.find({"zone_id": zone_id, "date": {"$gte": to_utc(d0), "$lte": to_utc(d1)}},
                                          {"_id": 0, "date": 1, "source": 1, "temperature_2m": 1, "precipitation": 1, "is_rain": 1, "is_snow": 1})
        df = pd.DataFrame(list(cur))
        if len(df):
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        return df

    def metrics(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.db.metrics.find({}, {"_id": 0})))

    def calendar(self) -> pd.DataFrame:
        df = pd.DataFrame(list(self.db.calendar.find({}, {"_id": 0})))
        if len(df):
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        return df

    def bench(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.db.bench.find({}, {"_id": 0})))


# --- static files (the 09a export) -------------------------------------------------
class StaticBackend:
    source = "static"

    def __init__(self, directory: Path = STATIC_DIR):
        self.dir = directory

    @lru_cache(maxsize=None)
    def _table(self, name: str) -> pd.DataFrame:
        df = pd.read_parquet(self.dir / f"{name}.parquet")
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def _preds(self) -> pd.DataFrame:
        df = self._table("predictions_daily")
        if "pred" not in df.columns:
            models = [c[len("pred_"):] for c in df.columns if c.startswith("pred_")]
            df["pred"] = [{m: (None if v is None else list(v)) for m in models if (v := row[f"pred_{m}"]) is not None}
                          for row in df[[f"pred_{m}" for m in models]].to_dict("records")]
            df.drop(columns=[f"pred_{m}" for m in models], inplace=True)
        return df

    def health(self) -> Health:
        try:
            counts = {"predictions_2025": len(self._preds()), "counts_15min": len(self._table("counts_daily")),
                      "weather_hourly": len(self._table("weather_daily")), "metrics": len(self._table("metrics")),
                      "zones": len(self._table("zones")), "calendar": len(self._table("calendar"))}
            return Health(self.source, True, f"snapshot files in {self.dir}", counts)
        except Exception as e:  # noqa: BLE001
            return Health(self.source, False, f"{self.dir}: {e}", {})

    def zones(self) -> pd.DataFrame:
        return self._table("zones").sort_values("zone_id").reset_index(drop=True)

    def main_model(self) -> dict:
        with open(self.dir / "main_model.json", encoding="utf-8") as f:
            return json.load(f)

    def date_range(self):
        d = self._preds()["date"]
        return d.min().date(), d.max().date()

    def day_predictions(self, d: date, horizon: int) -> pd.DataFrame:
        p = self._preds()
        m = (p["horizon"] == horizon) & (p["date"] == pd.Timestamp(d))
        return p.loc[m, ["zone_id", "y_true", "pred"]].sort_values("zone_id").reset_index(drop=True)

    def zone_predictions(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        p = self._preds()
        m = (p["zone_id"] == zone_id) & (p["date"] >= pd.Timestamp(d0)) & (p["date"] <= pd.Timestamp(d1))
        return p.loc[m, ["date", "horizon", "y_true", "pred"]].sort_values(["horizon", "date"]).reset_index(drop=True)

    def zone_counts(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        c = self._table("counts_daily")
        m = (c["zone_id"] == zone_id) & (c["date"] >= pd.Timestamp(d0)) & (c["date"] <= pd.Timestamp(d1))
        return c.loc[m, ["date", "n_total", "n_uber", "n_lyft", "day_total"]].reset_index(drop=True)

    def zone_weather(self, zone_id: int, d0: date, d1: date) -> pd.DataFrame:
        w = self._table("weather_daily")
        m = (w["zone_id"] == zone_id) & (w["date"] >= pd.Timestamp(d0)) & (w["date"] <= pd.Timestamp(d1))
        return w.loc[m, ["date", "source", "temperature_2m", "precipitation", "is_rain", "is_snow"]].reset_index(drop=True)

    def metrics(self) -> pd.DataFrame:
        return self._table("metrics")

    def calendar(self) -> pd.DataFrame:
        return self._table("calendar")

    def bench(self) -> pd.DataFrame:
        with open(self.dir / "bench.json", encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))


def get_backend():
    if os.environ.get("DATA_SOURCE", "mongo").lower() == "static":
        return StaticBackend()
    return MongoBackend(os.environ["MONGO_URI"])
