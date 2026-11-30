"""Cached wrappers around the backend for the Streamlit pages (plain arguments only, so st.cache_data can hash them)."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from data_access import BASELINES, expand_slots, get_backend, pred_name

ASSETS = Path(__file__).parent / "assets"


@st.cache_resource
def backend():
    return get_backend()


@st.cache_data(ttl=600)
def health():
    return backend().health()


@st.cache_data(ttl=3600)
def zones() -> pd.DataFrame:
    return backend().zones()


@st.cache_data(ttl=3600)
def zone_names() -> dict[int, str]:
    z = zones()
    return dict(zip(z["zone_id"].astype(int), z["zone"]))


@st.cache_data(ttl=3600)
def main_model() -> dict:
    return backend().main_model()


def main_pred(horizon: int) -> str:
    """Prediction key of the main model at a horizon, e.g. hgb2_fc24p."""
    mm = main_model().get("horizons", {}).get(f"h{horizon}", {})
    return mm.get("name") or mm.get("prediction_column", "").replace("y_pred_", "")


@st.cache_data(ttl=3600)
def date_range():
    return backend().date_range()


@st.cache_data(ttl=3600)
def geojson() -> dict:
    with open(ASSETS / "brooklyn_zones.geojson", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=600)
def day_predictions(d: date, horizon: int) -> pd.DataFrame:
    return backend().day_predictions(d, horizon)


@st.cache_data(ttl=600)
def zone_predictions_long(zone_id: int, d0: date, d1: date) -> pd.DataFrame:
    rows = backend().zone_predictions(zone_id, d0, d1)
    return expand_slots(rows, ["horizon"]) if len(rows) else rows


@st.cache_data(ttl=600)
def zone_counts(zone_id: int, d0: date, d1: date) -> pd.DataFrame:
    return backend().zone_counts(zone_id, d0, d1)


@st.cache_data(ttl=600)
def zone_weather_long(zone_id: int, d0: date, d1: date) -> pd.DataFrame:
    w = backend().zone_weather(zone_id, d0, d1)
    out = []
    for r in w.itertuples(index=False):
        d = pd.Timestamp(r.date)
        n = len(r.temperature_2m) if r.temperature_2m is not None else 24
        out.append(pd.DataFrame({
            "source": r.source, "hour_start": d + pd.to_timedelta(range(n), unit="h"),
            "temperature_2m": r.temperature_2m if r.temperature_2m is not None else [None] * n,
            "precipitation": r.precipitation if r.precipitation is not None else [None] * n,
            "is_rain": r.is_rain if r.is_rain is not None else [None] * n,
            "is_snow": r.is_snow if r.is_snow is not None else [None] * n}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["source", "hour_start", "temperature_2m", "precipitation", "is_rain", "is_snow"])


@st.cache_data(ttl=3600)
def _all_metrics() -> pd.DataFrame:
    return backend().metrics()


@st.cache_data(ttl=3600)
def metrics() -> pd.DataFrame:
    """Model and baseline scores (metrics/, weather_followup/); the latency experiment rows are kept apart."""
    m = _all_metrics()
    m = m[~m["file"].astype(str).str.startswith("latency/")].copy()
    m["pred"] = [pred_name(a, b) for a, b in zip(m["model"], m["weather_source"])]
    m["is_baseline"] = m["model"].isin(BASELINES)
    return m


@st.cache_data(ttl=3600)
def latency_metrics() -> pd.DataFrame:
    """Notebook 13: the deployment-under-latency comparison (latency/test.csv, validation.csv)."""
    m = _all_metrics()
    return m[m["file"].astype(str).str.startswith("latency/")].copy()


@st.cache_resource
def nolag_model():
    import planner
    return planner.load_model()


@st.cache_data(ttl=1800, show_spinner=False)
def hourly_weather(lat: float, lon: float, d: date):
    import planner
    return planner.fetch_hourly_weather(lat, lon, d)


@st.cache_data(ttl=3600)
def calendar() -> pd.DataFrame:
    return backend().calendar()


@st.cache_data(ttl=3600)
def bench() -> pd.DataFrame:
    return backend().bench()
