import pandas as pd
import plotly.express as px
import streamlit as st

import queries as q
from data_access import HORIZON_LABEL, label

st.set_page_config(page_title="Models vs baselines", page_icon="📊", layout="wide")
st.title("Models vs baselines")
st.caption("All scores are on 2025 (the test year), computed once after model selection on 2024. MAE and RMSE are in pickups per zone per 15-minute slot.")

m = q.metrics()
test = m[m["split"] == "test"]
names = q.zone_names()

horizon = st.radio("Horizon", [96, 4, 1], format_func=lambda h: HORIZON_LABEL[h], horizontal=True)
main = q.main_pred(horizon)
t = test[(test["horizon"] == horizon) & (test["group_type"] == "all")].copy()
t["name"] = t["pred"].map(label)
t["kind"] = t["is_baseline"].map({True: "baseline", False: "model"})
t.loc[t["pred"] == main, "kind"] = "main model"
t = t.sort_values("mae")

fig = px.bar(t, x="mae", y="name", color="kind", orientation="h", text=t["mae"].round(3),
             color_discrete_map={"main model": "#f2c200", "model": "#9aa0a6", "baseline": "#d9d9d2"},
             labels={"mae": "MAE (2025)", "name": ""})
fig.update_traces(textposition="outside")
fig.update_layout(height=max(360, 32 * len(t) + 60), margin={"l": 10, "r": 40, "t": 10, "b": 10},
                  yaxis={"categoryorder": "total descending", "automargin": True}, legend={"orientation": "h", "y": 1.06}, legend_title="")
st.plotly_chart(fig, width="stretch")
with st.expander("Table: MAE and RMSE for every model at this horizon"):
    st.dataframe(t[["name", "mae", "rmse", "n_rows"]].rename(columns={"name": "model", "mae": "MAE", "rmse": "RMSE", "n_rows": "rows"}).round(4),
                 hide_index=True, width="stretch")

st.divider()
base = test[(test["horizon"] == horizon) & test["is_baseline"] & (test["group_type"] == "all")].sort_values("mae")
baseline = base["pred"].iloc[0] if len(base) else "four_week_avg"
st.subheader(f"{label(main)} vs {label(baseline)}")

sub = test[(test["horizon"] == horizon) & (test["pred"].isin([main, baseline]))]
z = sub[sub["group_type"] == "zone"].pivot_table(index="group_value", columns="pred", values="mae")
if main in z.columns and baseline in z.columns:
    z = z.rename(columns={main: "model", baseline: "baseline"})
    z.index = pd.to_numeric(z.index, errors="coerce").astype(int)
    z["zone"] = z.index.map(names)
    z["improvement %"] = 100 * (1 - z["model"] / z["baseline"])
    z = z.sort_values("improvement %", ascending=False)
    better = int((z["improvement %"] > 0).sum())
    st.caption(f"By zone: the model beats the baseline in {better} of {len(z)} zones. Bars show MAE improvement over the baseline.")
    fig = px.bar(z.reset_index(), x="zone", y="improvement %", hover_data={"model": ":.3f", "baseline": ":.3f"}, color_discrete_sequence=["#f2c200"])
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 10, "b": 120}, xaxis_tickangle=-60)
    st.plotly_chart(fig, width="stretch")

hr = sub[sub["group_type"] == "hour"].copy()
if len(hr):
    hr["hour"] = pd.to_numeric(hr["group_value"], errors="coerce").astype(int)
    hr["name"] = hr["pred"].map(label)
    fig = px.line(hr.sort_values("hour"), x="hour", y="mae", color="name", markers=True, labels={"mae": "MAE", "hour": "hour of day (New York)"},
                  color_discrete_sequence=["#f2c200", "#9aa0a6"])
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend_title="")
    st.caption("By hour of day")
    st.plotly_chart(fig, width="stretch")

dt = sub[sub["group_type"] == "day_type"].copy()
if len(dt):
    dt["name"] = dt["pred"].map(label)
    st.caption("By day type")
    st.dataframe(dt.pivot_table(index="group_value", columns="name", values="mae").round(3), width="stretch")
