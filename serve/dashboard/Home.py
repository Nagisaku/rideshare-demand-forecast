import streamlit as st

import queries as q
from data_access import HORIZON_LABEL, label

st.set_page_config(page_title="Brooklyn Rideshare Demand Forecast", page_icon="🗺️", layout="wide")

st.title("Brooklyn Rideshare Demand Forecast")
st.caption("CS-GY 6513 Big Data · Fall 2026 · Uber and Lyft pickups in the 61 taxi zones of Brooklyn, 15-minute bins, 2024–2025")

h = q.health()
if not h.ok:
    st.error(f"Data source `{h.source}` unavailable: {h.detail}")
    st.stop()

m = q.metrics()
test_all = m[(m["split"] == "test") & (m["group_type"] == "all")]
cols = st.columns(3)
for col, hz in zip(cols, (96, 4, 1)):
    main = q.main_pred(hz)
    row = test_all[(test_all["horizon"] == hz) & (test_all["pred"] == main)]
    base = test_all[(test_all["horizon"] == hz) & test_all["is_baseline"]].sort_values("mae").head(1)
    if len(row) and len(base):
        mae, bmae = float(row["mae"].iloc[0]), float(base["mae"].iloc[0])
        col.metric(f"{HORIZON_LABEL[hz]} · 2025 MAE", f"{mae:.2f}", f"{100 * (mae / bmae - 1):.1f}% vs best baseline ({bmae:.2f})", delta_color="inverse")
        col.caption(f"{label(main)} vs {label(base['pred'].iloc[0])}")

st.divider()
left, right = st.columns([3, 2])
with left:
    st.subheader("What is here")
    st.page_link("pages/1_Zone_Map.py", label="Zone map — actual vs predicted pickups for any 2025 day and 15-minute slot", icon="🗺️")
    st.page_link("pages/2_Zone_Timeline.py", label="Zone timeline — one zone over a few days, three horizons, with weather", icon="📈")
    st.page_link("pages/3_Models.py", label="Models vs baselines — 2025 test scores, by zone and by hour", icon="📊")
    st.page_link("pages/4_Weather_Versions.py", label="Weather versions — does the day-ahead model gain from forecast weather?", icon="🌧️")
    st.page_link("pages/5_Data_Scale.py", label="Data scale — from 128 million trips to this dashboard", icon="🗄️")
    st.page_link("pages/6_Deployment.py", label="Deployment — what the two-month data delay costs, and the model that runs without lags", icon="🚦")
    st.page_link("pages/7_Trip_Planner.py", label="Trip planner — pick a zone, date and time; get a live demand forecast to choose when to book", icon="🧭")
with right:
    st.subheader("Serving layer")
    st.write(f"Data source: `{h.source}` · {h.detail}")
    st.dataframe({"collection": list(h.collections), "documents": list(h.collections.values())}, hide_index=True, width="stretch")

st.caption("Forecast target: pickups per zone per 15-minute slot. Models are trained on 2024 with 4-fold weekly cross-validation and scored once on 2025. "
           "Weather: HRRR via Open-Meteo, as the forecast issued 24 h earlier (for the day-ahead task) and as the archived analysis.")
