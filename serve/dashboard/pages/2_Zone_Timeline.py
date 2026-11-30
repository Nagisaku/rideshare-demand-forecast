from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import queries as q
from data_access import HORIZON_LABEL, label

st.set_page_config(page_title="Zone timeline", page_icon="📈", layout="wide")
st.title("Zone timeline")

d0, d1 = q.date_range()
names = q.zone_names()
zones = q.zones()
with st.sidebar:
    st.header("Pick a zone and a window")
    default_zone = int(zones.sort_values("n_total_2025", ascending=False)["zone_id"].iloc[0])
    zone_id = st.selectbox("Zone", list(names), index=list(names).index(default_zone), format_func=lambda z: f"{z} · {names[z]}")
    start = st.date_input("Start date", value=date(2025, 3, 3), min_value=d0, max_value=d1)
    days = st.slider("Days", 1, 14, 7)
    horizons = st.multiselect("Horizons", [96, 4, 1], default=[96], format_func=lambda h: HORIZON_LABEL[h])
    show_baseline = st.checkbox("Show four-week-average baseline", value=True)
    weather_source = st.selectbox("Weather overlay", ["forecast24", "analysis", "none"],
                                  format_func=lambda s: {"forecast24": "forecast issued 24 h earlier", "analysis": "archived analysis", "none": "none"}[s])

end = min(start + timedelta(days=days - 1), d1)
long = q.zone_predictions_long(zone_id, start, end)
if long.empty:
    st.warning("No predictions in that window.")
    st.stop()

rows = 2 if weather_source != "none" else 1
fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28] if rows == 2 else [1],
                    vertical_spacing=0.05, specs=[[{}], [{"secondary_y": True}]] if rows == 2 else [[{}]])
h0 = long[long["horizon"] == long["horizon"].min()]
fig.add_trace(go.Scatter(x=h0["bin_start"], y=h0["y_true"], name="actual", line={"color": "#141414", "width": 1.6}), row=1, col=1)
palette = {96: "#f2c200", 4: "#1f77b4", 1: "#2ca02c"}
for h in horizons:
    part = long[long["horizon"] == h]
    m = q.main_pred(h)
    if m in part.columns:
        fig.add_trace(go.Scatter(x=part["bin_start"], y=part[m], name=f"{HORIZON_LABEL[h]} · {label(m)}",
                                 line={"color": palette.get(h, "#888"), "width": 1.4}), row=1, col=1)
if show_baseline and "four_week_avg" in h0.columns:
    fig.add_trace(go.Scatter(x=h0["bin_start"], y=h0["four_week_avg"], name="four-week average", line={"color": "#999", "width": 1, "dash": "dot"}), row=1, col=1)

if rows == 2:
    w = q.zone_weather_long(zone_id, start, end)
    w = w[w["source"] == weather_source]
    fig.add_trace(go.Bar(x=w["hour_start"], y=w["precipitation"], name="precipitation (mm/h)", marker_color="#4c9ed9", opacity=0.8), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=w["hour_start"], y=w["temperature_2m"], name="temperature (°C)", line={"color": "#d62728", "width": 1}), row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="mm/h", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="°C", row=2, col=1, secondary_y=True)
fig.update_yaxes(title_text="pickups per 15 min", row=1, col=1)
fig.update_layout(height=560 if rows == 2 else 440, margin={"l": 10, "r": 10, "t": 30, "b": 10}, legend={"orientation": "h", "y": 1.08},
                  title=f"Zone {zone_id} {names[zone_id]} · {start:%Y-%m-%d} to {end:%Y-%m-%d}")
st.plotly_chart(fig, width="stretch")

# window scores
score = []
for h in horizons:
    part = long[long["horizon"] == h]
    m = q.main_pred(h)
    if m in part.columns:
        err = (part[m] - part["y_true"]).abs()
        row = {"horizon": HORIZON_LABEL[h], "model": label(m), "MAE": err.mean(), "rows": int(err.notna().sum())}
        if "four_week_avg" in part.columns:
            row["four-week avg MAE"] = (part["four_week_avg"] - part["y_true"]).abs().mean()
        score.append(row)
if score:
    st.caption("Scores inside this window")
    st.dataframe(pd.DataFrame(score).round(2), hide_index=True, width="stretch")

counts = q.zone_counts(zone_id, start, end)
if len(counts):
    counts = counts.assign(uber=[int(np.sum(v)) for v in counts["n_uber"]], lyft=[int(np.sum(v)) for v in counts["n_lyft"]])
    counts["date"] = pd.to_datetime(counts["date"]).dt.strftime("%a %Y-%m-%d")
    st.caption("Daily totals")
    st.dataframe(counts[["date", "day_total", "uber", "lyft"]], hide_index=True, width="stretch")
