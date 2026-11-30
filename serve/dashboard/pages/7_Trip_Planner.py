from datetime import date, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import planner
import queries as q
from data_access import slot_label

st.set_page_config(page_title="Trip planner", page_icon="🧭", layout="wide")
st.title("Trip planner")
st.caption("Pick a zone, a date and a time. The lag-free model (calendar + precipitation forecast, no recent counts needed) predicts "
           "Uber + Lyft pickups per 15 minutes for the whole day, so you can see which slot around your time is the quietest.")

model, info = q.nolag_model()
if model is None:
    st.warning("The lag-free model is not in the export yet (serve_export/model_nolag/: run notebooks 13 and 09b).")
    st.stop()

names = q.zone_names()
zones = q.zones().set_index("zone_id")
d0, d1 = q.date_range()
FETCH, CUSTOM = "Fetch from Open-Meteo", "Custom"


def use_now():
    n = planner.now_ny()
    st.session_state["plan_date"] = n.date()
    st.session_state["plan_time"] = time(n.hour, (n.minute // 15) * 15)
    st.session_state["plan_wx"] = FETCH


if "plan_date" not in st.session_state:
    use_now()

with st.sidebar:
    st.header("When and where")
    st.button("Use current New York time", on_click=use_now, width="stretch")
    busiest = int(zones.sort_values("n_total_2025", ascending=False).index[0])
    zone_id = st.selectbox("Zone", list(names), index=list(names).index(busiest), format_func=lambda z: f"{z} · {names[z]}")
    d = st.date_input("Date", key="plan_date", min_value=date(2024, 1, 1), max_value=date(2027, 12, 31))
    t = st.time_input("Time", key="plan_time", step=timedelta(minutes=15))
    window = st.slider("Window around that time (hours)", 1, 4, 2)
    wx_mode = st.radio("Precipitation", [FETCH, CUSTOM], key="plan_wx",
                       help="The model uses the precipitation forecast for the target hour and the 6-hour sum ending there.")
    if wx_mode == CUSTOM:
        precip = st.number_input("At that hour (mm/h)", 0.0, 50.0, 0.0, 0.1)
        precip6 = st.number_input("Previous 6 hours (mm)", 0.0, 200.0, 0.0, 0.5)
    show_ref = st.checkbox("Show a comparable 2025 day (actual pickups)", value=True)

lat, lon = float(zones.loc[zone_id, "latitude"]), float(zones.loc[zone_id, "longitude"])
hourly, wx_note = None, ""
if wx_mode == FETCH:
    src = planner.weather_source_for(d)
    if src is None:
        wx_note = f"{d} is beyond the 16-day forecast horizon: the model runs without a precipitation value (treated as unknown). Use Custom to assume rain."
    else:
        try:
            hourly = q.hourly_weather(lat, lon, d)
            wx_note = ("Precipitation from Open-Meteo " + ("forecast" if src == "forecast" else "ERA5 archive") + f" for the zone point ({lat:.3f}, {lon:.3f}).")
        except Exception as e:  # noqa: BLE001
            wx_note = f"Weather fetch failed ({e}); the model runs without a precipitation value."
else:
    hourly = planner.hourly_from_custom(d, precip, precip6)
    wx_note = f"Custom precipitation: {precip:.1f} mm/h at every hour, 6-hour sum {precip6:.1f} mm."

day = planner.predict_day(model, info, zone_id, d, hourly)
target = t.hour * 4 + t.minute // 15
w0, w1 = max(0, target - window * 4), min(95, target + window * 4)
win = day.iloc[w0:w1 + 1]
at = day.iloc[target]
quiet, busy = win.loc[win["pred"].idxmin()], win.loc[win["pred"].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"At {slot_label(target)}", f"{at['pred']:.1f}", "predicted pickups per 15 min", delta_color="off")
c2.metric(f"Quietest in window · {slot_label(int(quiet['slot']))}", f"{quiet['pred']:.1f}", f"{100 * (quiet['pred'] / at['pred'] - 1):+.0f}% vs your time" if at["pred"] > 0 else "", delta_color="inverse")
c3.metric(f"Busiest in window · {slot_label(int(busy['slot']))}", f"{busy['pred']:.1f}", f"{100 * (busy['pred'] / at['pred'] - 1):+.0f}% vs your time" if at["pred"] > 0 else "", delta_color="inverse")
c4.metric("Whole day", f"{day['pred'].sum():,.0f}", "predicted pickups", delta_color="off")

ref = None
if show_ref:
    c = planner.comparable_2025_day(d, d0, d1)
    long = q.zone_predictions_long(zone_id, c, c)
    if len(long):
        part = long[long["horizon"] == long["horizon"].max()]
        ref = pd.DataFrame({"slot": part["slot"].to_numpy(), "y_true": part["y_true"].to_numpy()})
        ref.attrs["date"] = c

fig = make_subplots(specs=[[{"secondary_y": True}]])
x = [slot_label(s) for s in day["slot"]]
fig.add_trace(go.Bar(x=day["slot"], y=day["pred"], name=f"predicted · {d:%a %Y-%m-%d}", customdata=x,
                     marker_color=["#f2c200" if w0 <= s <= w1 else "#e6e0c8" for s in day["slot"]],
                     hovertemplate="%{customdata}<br>%{y:.1f} pickups<extra></extra>"))
if ref is not None:
    fig.add_trace(go.Scatter(x=ref["slot"], y=ref["y_true"], name=f"actual · {ref.attrs['date']:%a %Y-%m-%d} (comparable 2025 day)",
                             customdata=[slot_label(int(s)) for s in ref["slot"]], line={"color": "#141414", "width": 1.4, "dash": "dot"},
                             hovertemplate="%{customdata}<br>%{y:.0f} pickups<extra></extra>"))
if day["precipitation"].notna().any():
    hp = day.groupby(day["slot"] // 4)["precipitation"].first()
    fig.add_trace(go.Scatter(x=hp.index * 4 + 1.5, y=hp.values, name="precipitation (mm/h)", line={"color": "#4c9ed9", "width": 1}, mode="lines+markers",
                             hovertemplate="%{y:.2f} mm/h<extra></extra>"), secondary_y=True)
    fig.update_yaxes(title_text="mm/h", secondary_y=True, rangemode="tozero")
fig.add_vline(x=target, line_color="#141414", line_width=1.5, annotation_text="your time", annotation_position="top")
fig.update_yaxes(title_text="pickups per 15 min", secondary_y=False)
fig.update_layout(height=440, margin={"l": 10, "r": 10, "t": 30, "b": 10}, legend={"orientation": "h", "y": 1.1}, barmode="overlay",
                  title=f"Zone {zone_id} {names[zone_id]} · {d:%A %Y-%m-%d} · window {slot_label(w0)}–{slot_label(w1)}",
                  xaxis={"tickmode": "array", "tickvals": list(range(0, 96, 8)), "ticktext": [slot_label(s) for s in range(0, 96, 8)], "range": [-0.5, 95.5]})
st.plotly_chart(fig, width="stretch")
st.caption(wx_note)

left, right = st.columns(2)
with left:
    st.subheader("Slots in your window, quietest first")
    tbl = win.assign(time=[slot_label(s) for s in win["slot"]]).sort_values("pred")[["time", "pred", "precipitation"]]
    tbl = tbl.rename(columns={"pred": "predicted pickups", "precipitation": "precipitation mm/h"}).round({"predicted pickups": 1, "precipitation mm/h": 2})
    st.dataframe(tbl, hide_index=True, width="stretch", height=min(400, 38 * (len(tbl) + 1)))
with right:
    st.subheader("How to read this")
    st.markdown(
        "- The number is **expected Uber + Lyft pickups in the zone per 15 minutes**, a proxy for how busy the zone is, not a price or a wait time.\n"
        "- The model knows the calendar (weekday, month, holidays, NYC events) and the precipitation forecast. It does **not** know last week's counts, "
        "because TLC publishes them two months late; that is why it can score any date. On 2025 its MAE is "
        f"{info.get('test_mae', float('nan')):.2f} pickups per slot against {5.12:.2f} for the main model with true lags (see Deployment).\n"
        "- The dotted line is the actual count on the closest 2025 date with the same weekday, for scale.\n"
        "- Quiet slots are where a rider competes with fewer requests; the busiest slot of a typical zone is the evening rush.")

with st.expander("Model inputs for this day"):
    st.dataframe(planner.day_frame(info, zone_id, d, hourly).assign(time=x)[["time"] + info["features"]], hide_index=True, width="stretch", height=300)
