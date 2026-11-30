import pandas as pd
import plotly.express as px
import streamlit as st

import queries as q
from data_access import WEATHER_LABEL, label

st.set_page_config(page_title="Weather versions", page_icon="🌧️", layout="wide")
st.title("Weather versions (day-ahead task)")
st.markdown(
    "The day-ahead model (HGB round 2, 1 day ahead) was trained with four weather settings. "
    "`forecast issued 24 h earlier` is the honest version: it only uses what a forecaster had the day before. "
    "`analysis at target hour` is an upper bound: it uses the weather that actually happened. "
    "`precipitation forecast only` was designed after the first 2025 results were seen; it was adopted by a rule written "
    "beforehand that uses 2024 validation only. The report keeps both the original and the precipitation-only main model.")

m = q.metrics()
h96 = m[(m["horizon"] == 96) & (m["model"] == "hgb2") & (m["split"] == "test")].copy()
order = [w for w in ["none", "fc24", "fc24p", "an_t"] if w in set(h96["weather_source"])]
h96["version"] = pd.Categorical(h96["weather_source"].map(WEATHER_LABEL), [WEATHER_LABEL[w] for w in order], ordered=True)
colors = {WEATHER_LABEL["none"]: "#9aa0a6", WEATHER_LABEL["fc24"]: "#4c9ed9", WEATHER_LABEL["fc24p"]: "#f2c200", WEATHER_LABEL["an_t"]: "#2ca02c"}

overall = h96[h96["group_type"].isin(["all", "fc24_available"])].copy()
overall["rows"] = overall["group_type"].map({"all": "all 2025 rows", "fc24_available": "rows with a forecast"}) + " · " + overall["group_value"].astype(str)
overall = overall[(overall["group_type"] == "all") | (overall["group_value"] == "1")]
overall["rows"] = overall["group_type"].map({"all": "all 2025 rows", "fc24_available": "rows where the forecast exists"})
c1, c2 = st.columns([3, 2])
with c1:
    fig = px.bar(overall.sort_values("version"), x="rows", y="mae", color="version", barmode="group", text=overall["mae"].round(4),
                 color_discrete_map=colors, labels={"mae": "MAE (2025)", "rows": ""})
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend_title="")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.dataframe(overall.pivot_table(index="version", columns="rows", values="mae", observed=True).round(4), width="stretch")
    st.caption("The forecast version has no values for 462 hours per zone (two gaps in the archive), so the fair comparison is on the rows where the forecast exists.")

st.divider()
st.subheader("By month")
mo = h96[h96["group_type"] == "month"].copy()
mo["month"] = pd.to_numeric(mo["group_value"], errors="coerce").astype(int)
fig = px.line(mo.sort_values(["version", "month"]), x="month", y="mae", color="version", markers=True, color_discrete_map=colors, labels={"mae": "MAE"})
fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend_title="", xaxis={"dtick": 1})
st.plotly_chart(fig, width="stretch")
st.caption("January and February 2025 were unusually cold; the version with temperature and wind extrapolated badly there, which is why the precipitation-only version was tried.")

st.subheader("By weather at the target hour (archived analysis)")
wx = h96[h96["group_type"] == "weather"].copy()
if len(wx):
    tbl = wx.pivot_table(index="group_value", columns="version", values="mae", observed=True).round(4)
    tbl = tbl.reindex([g for g in ["dry", "rain", "snow"] if g in tbl.index])
    n = wx[wx["version"] == tbl.columns[0]].set_index("group_value")["n_rows"]
    tbl.insert(0, "rows", [int(n.get(g, 0)) for g in tbl.index])
    st.dataframe(tbl, width="stretch")
    st.caption("Rain hours improve with forecast precipitation; snow hours stay worse than the no-weather version because the forecast archive has almost no snowfall signal before December 2024.")
