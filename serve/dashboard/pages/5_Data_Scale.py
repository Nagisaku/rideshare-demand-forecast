import pandas as pd
import streamlit as st

import queries as q

st.set_page_config(page_title="Data scale", page_icon="🗄️", layout="wide")
st.title("Data scale")

st.subheader("From raw trips to this dashboard")
stages = pd.DataFrame([
    ["TLC high-volume FHV trip files, 24 months", "483,060,132 trips · 11.74 GB Parquet", "Spark (PySpark 4, local mode on Colab)"],
    ["Filtered to Brooklyn pickups, cleaned", "128,484,782 trips · 4.48 GB Parquet", "two-pass scan + small-file dedup, 47 min"],
    ["Aggregated: 61 zones × 15-minute slots × 731 days", "4,280,736 rows (zero-filled grid, DST flagged)", "Spark"],
    ["Features: lags, calendar, two weather versions", "4,280,736 rows × 55 columns", "Spark window functions"],
    ["Models: 3 horizons, baselines, HGB, RF, Spark MLlib", "2024 4-fold weekly CV, 2025 scored once", "scikit-learn + Spark MLlib"],
    ["Serving layer: zone × day buckets", "44,591 count docs · 89,182 weather docs · 66,795 prediction docs · 391 MB", "MongoDB 8 (self-hosted, Docker)"],
], columns=["stage", "size", "tool"])
st.dataframe(stages, hide_index=True, width="stretch")

h = q.health()
c1, c2 = st.columns(2)
with c1:
    st.subheader("Serving collections now")
    st.dataframe({"collection": list(h.collections), "documents": list(h.collections.values())}, hide_index=True, width="stretch")
with c2:
    st.subheader("Main model")
    mm = q.main_model()
    rows = []
    for hz, info in mm.get("horizons", {}).items():
        rows.append({"horizon": hz, "model": info.get("name"), "2025 MAE": info.get("test_mae_2025"), "2024 CV MAE": info.get("validation_mae_2024")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if "note" in mm.get("horizons", {}).get("h96", {}):
        st.caption(mm["horizons"]["h96"]["note"])

st.divider()
st.subheader("Scalability experiments (bench/)")
b = q.bench()
if len(b):
    files = sorted(b["bench_file"].dropna().unique())
    pick = st.selectbox("Experiment file", files)
    part = b[b["bench_file"] == pick].dropna(axis=1, how="all")
    st.dataframe(part.drop(columns=["bench_file"]), hide_index=True, width="stretch")
    st.caption("A: driver memory · B: single-file pandas vs Spark · C: months of data vs time · D: file format · E: partition pruning · F: Spark settings · G: training months vs error (in metrics).")
else:
    st.info("No bench rows loaded.")
