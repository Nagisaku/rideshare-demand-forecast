from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import queries as q
from data_access import HORIZON_LABEL, label, slot_label

st.set_page_config(page_title="Zone map", page_icon="🗺️", layout="wide")
st.title("Zone map")

d0, d1 = q.date_range()
with st.sidebar:
    st.header("Pick a moment")
    day = st.date_input("Date (2025)", value=date(2025, 7, 4) if d0 <= date(2025, 7, 4) <= d1 else d0, min_value=d0, max_value=d1)
    horizon = st.radio("Forecast horizon", [96, 4, 1], format_func=lambda h: HORIZON_LABEL[h], horizontal=False)
    mode = st.radio("Time window", ["one 15-minute slot", "whole day"], horizontal=False)
    slot = st.slider("Slot (New York time)", 0, 95, 72, format="%d") if mode == "one 15-minute slot" else None
    if slot is not None:
        st.caption(f"{slot_label(slot)}–{slot_label(slot + 1) if slot < 95 else '24:00'}")
    layer = st.radio("Colour by", ["actual", "predicted", "error (predicted − actual)", "absolute error"])

rows = q.day_predictions(day, horizon)
if rows.empty:
    st.warning("No predictions for that day.")
    st.stop()

main = q.main_pred(horizon)
models = sorted({k for p in rows["pred"] for k in p})
model = st.sidebar.selectbox("Model", models, index=models.index(main) if main in models else 0, format_func=label)

names = q.zone_names()
def pick(arr):
    a = np.asarray(arr, dtype="float64")
    return float(a[slot]) if slot is not None else float(np.nansum(a))
df = pd.DataFrame({
    "zone_id": rows["zone_id"].astype(int),
    "zone": rows["zone_id"].astype(int).map(names),
    "actual": [pick(v) for v in rows["y_true"]],
    "predicted": [pick(p.get(model)) if p.get(model) is not None else np.nan for p in rows["pred"]],
})
df["error (predicted − actual)"] = df["predicted"] - df["actual"]
df["absolute error"] = df["error (predicted − actual)"].abs()

diverging = layer.startswith("error")
fig = px.choropleth_map(
    df, geojson=q.geojson(), locations="zone_id", featureidkey="id", color=layer,
    color_continuous_scale="RdBu_r" if diverging else "YlOrRd",
    color_continuous_midpoint=0 if diverging else None,
    hover_name="zone", hover_data={"zone_id": True, "actual": ":.1f", "predicted": ":.1f", "error (predicted − actual)": ":.1f"},
    map_style="carto-positron", center={"lat": 40.65, "lon": -73.95}, zoom=10.2, opacity=0.75,
)
fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=620, coloraxis_colorbar={"title": layer})
st.plotly_chart(fig, width="stretch")

when = f"{day:%a %Y-%m-%d} {slot_label(slot)}" if slot is not None else f"{day:%a %Y-%m-%d}, whole day"
tot_a, tot_p = df["actual"].sum(), df["predicted"].sum()
mae = df["absolute error"].mean()
st.markdown(f"**{when}** · {label(model)} · {HORIZON_LABEL[horizon]} — actual {tot_a:,.0f} pickups, predicted {tot_p:,.0f}, "
            f"mean absolute error per zone {mae:.1f}")

c1, c2 = st.columns(2)
with c1:
    st.caption("Busiest zones")
    st.dataframe(df.sort_values("actual", ascending=False).head(10)[["zone_id", "zone", "actual", "predicted", "error (predicted − actual)"]].round(1),
                 hide_index=True, width="stretch")
with c2:
    st.caption("Largest errors")
    st.dataframe(df.sort_values("absolute error", ascending=False).head(10)[["zone_id", "zone", "actual", "predicted", "error (predicted − actual)"]].round(1),
                 hide_index=True, width="stretch")
