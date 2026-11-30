import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import queries as q

st.set_page_config(page_title="Deployment", page_icon="🚦", layout="wide")
st.title("Deployment under data latency")
st.markdown(
    "TLC publishes trip records monthly, **about two months after the month ends**. At a real forecast time the last two "
    "months of pickup counts do not exist, so every lag feature of the day-ahead model (yesterday, the last 7 days, the same slot "
    "in the last 4 weeks) is missing. This page measures what that costs on 2025 and shows the model that runs without lags, "
    "which is the one behind the trip planner.\n\n"
    "**Rule used for 2025:** a target day in month *m* is forecast with counts known up to the last day of month *m − 2*, "
    "the data month published at the start of *m*. The gap between the last known count and the target day is 29 to 62 days.")

METHODS = ["hgb2", "four_week_avg", "recursive", "proxy_lags", "hgb_nolag", "seasonal_52w", "profile_2024"]
LABELS = {"hgb2": "main model, true lags (not deployable)", "four_week_avg": "four-week average, true lags (not deployable)",
          "recursive": "main model, recursive (own predictions fed back as lags)", "proxy_lags": "main model, lags from 52 weeks earlier × growth",
          "hgb_nolag": "HGB, calendar + precipitation forecast, no lags", "seasonal_52w": "same slot 52 weeks earlier × growth (no model)",
          "profile_2024": "2024 profile: zone × weekday × slot (no model)"}
COLORS = {"hgb2": "#1f1f1f", "four_week_avg": "#7a7a7a", "recursive": "#4c9ed9", "proxy_lags": "#2ca02c",
          "hgb_nolag": "#f2c200", "seasonal_52w": "#b5b5ad", "profile_2024": "#d9d9d2"}
DEPLOYABLE = {"hgb2": False, "four_week_avg": False}

lm = q.latency_metrics()
if lm.empty:
    st.info("No latency rows in the metrics table yet (run notebooks 13 and 09b, then reload the small tables).")
    st.stop()
test = lm[lm["split"] == "test"]
overall = test[test["group_type"] == "all"].set_index("model").reindex([m for m in METHODS if m in set(test["model"])])

ref = float(overall.loc["hgb2", "mae"]) if "hgb2" in overall.index else None
best_dep = overall[[DEPLOYABLE.get(m, True) for m in overall.index]]["mae"].idxmin()
c1, c2, c3 = st.columns(3)
if ref is not None:
    c1.metric("Main model with true lags · 2025 MAE", f"{ref:.3f}", "needs counts that do not exist at forecast time", delta_color="off")
    bd = float(overall.loc[best_dep, "mae"])
    c2.metric(f"Best deployable · {best_dep}", f"{bd:.3f}", f"{100 * (bd / ref - 1):+.1f}% vs true lags", delta_color="inverse")
    if "four_week_avg" in overall.index:
        fw = float(overall.loc["four_week_avg", "mae"])
        c3.metric("Four-week-average baseline (true lags)", f"{fw:.3f}", f"deployable model is {100 * (1 - bd / fw):.1f}% better", delta_color="off")

st.subheader("Seven ways to forecast 2025 at one day ahead, same 2,137,440 rows")
o = overall.iloc[::-1]
fig = go.Figure(go.Bar(
    x=o["mae"], y=[LABELS[m] for m in o.index], orientation="h", text=[f"{v:.3f}" for v in o["mae"]], textposition="outside",
    marker={"color": [COLORS[m] for m in o.index], "pattern": {"shape": ["" if DEPLOYABLE.get(m, True) else "/" for m in o.index], "fgcolor": "white", "solidity": 0.35}},
    hovertemplate="%{y}<br>MAE %{x:.4f}<extra></extra>"))
fig.update_layout(height=380, margin={"l": 10, "r": 60, "t": 10, "b": 10}, xaxis_title="2025 MAE, pickups per zone per 15 min", yaxis={"automargin": True})
st.plotly_chart(fig, width="stretch")
st.caption("Hatched bars use the true recent counts and cannot run live. Recursion and the 52-week proxy keep the main model but feed it "
           "substitute lags; the no-lag model drops them altogether and is the best of the deployable options.")

st.divider()
left, right = st.columns([3, 2])
with left:
    st.subheader("Error by data gap")
    g = test[test["group_type"] == "gap_days"].copy()
    g["gap_days"] = pd.to_numeric(g["group_value"], errors="coerce")
    g = g.dropna(subset=["gap_days"]).sort_values("gap_days")
    g["method"] = g["model"].map(LABELS)
    fig = px.line(g, x="gap_days", y="mae", color="model", color_discrete_map=COLORS, labels={"gap_days": "days between the last known count and the target day", "mae": "MAE"},
                  category_orders={"model": METHODS})
    fig.for_each_trace(lambda t: t.update(name=LABELS.get(t.name, t.name)))
    if ref is not None:
        fig.add_hline(y=ref, line_dash="dash", line_color=COLORS["hgb2"], annotation_text="main model, true lags", annotation_position="bottom right")
    fig.update_layout(height=400, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend={"orientation": "h", "y": -0.25}, legend_title="")
    st.plotly_chart(fig, width="stretch")
    st.caption("The recursive run is the only one whose error depends on the gap: at a gap of one day it equals the main model, climbs "
               "within three days and then stays flat instead of diverging. The curve includes the warm-up days of each monthly run (gaps 1–31).")
with right:
    st.subheader("No-lag model: 2024 cross-validation")
    v = lm[(lm["split"].str.startswith("fold") | (lm["split"] == "cv_mean")) & (lm["group_type"] == "all") & (lm["model"] == "hgb_nolag")]
    if len(v):
        st.dataframe(v.pivot_table(index="model", columns="split", values="mae").round(4), width="stretch")
    model, info = q.nolag_model()
    if info:
        st.markdown(f"**Features ({len(info['features'])}):** " + ", ".join(f"`{c}`" for c in info["features"]))
        st.caption(f"Settings: locked round-2 HGB (config {info.get('config')}, {info.get('n_iter')} iterations, fit {info.get('seconds_fit')} s on 2024); "
                   f"scikit-learn {info.get('sklearn')}. 2025 MAE {info.get('test_mae'):.4f}, RMSE {info.get('test_rmse'):.4f}.")
    else:
        st.caption("Model file not in the export (serve_export/model_nolag/).")

st.divider()
st.subheader("By month and by weather")
c1, c2 = st.columns([3, 2])
with c1:
    mo = test[test["group_type"] == "month"].copy()
    mo["month"] = pd.to_numeric(mo["group_value"], errors="coerce").astype(int)
    fig = px.line(mo.sort_values(["model", "month"]), x="month", y="mae", color="model", markers=True, color_discrete_map=COLORS,
                  labels={"mae": "MAE", "month": "month of 2025"}, category_orders={"model": METHODS})
    fig.for_each_trace(lambda t: t.update(name=LABELS.get(t.name, t.name), line={"dash": "dash"} if not DEPLOYABLE.get(t.name, True) else {}))
    fig.update_layout(height=400, margin={"l": 10, "r": 10, "t": 10, "b": 10}, xaxis={"dtick": 1}, legend={"orientation": "h", "y": -0.2}, legend_title="")
    st.plotly_chart(fig, width="stretch")
with c2:
    wx = test[test["group_type"] == "weather"]
    if len(wx):
        t = wx.pivot_table(index="group_value", columns="model", values="mae").reindex(["dry", "rain", "snow"])
        t = t[[m for m in METHODS if m in t.columns]].round(3)
        st.dataframe(t, width="stretch")
        st.caption("MAE by the archived weather at the target hour. Snow hours are where the no-lag model loses most: "
                   "the precipitation forecast carries almost no snowfall signal, and without lags nothing else tells it the day is unusual.")

st.caption("Why this matters for the report: the best model is not the one that can be deployed on public data. The architecture would accept a live "
           "count feed (the recursive and true-lag rows show what it would buy); the public data only allows the no-lag model.")
