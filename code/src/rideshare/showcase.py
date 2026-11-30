"""Model showcase (notebook 10): what the trained models are, how well they do on 2025, and one
random 2025 record run through every saved model next to its true count and the baselines.

Read-only: nothing here retrains a model or rewrites a metric. It loads models/<h>/<name>/
(params.json + model.joblib), metrics/*.csv, the 2025 rows of features/zone_15min and the
combined 2025 predictions (for the MLlib models, which need Spark to run).
Chart text is English: Colab has no CJK font by default.

MAIN says which h = 96 model the charts treat as the main one. Notebook 10 keeps the defaults (forecast weather,
all columns); notebook 12b calls precip_main.activate(), which switches to the precipitation-only model, its own
merged prediction file and figure folder, and adds its metrics (kept outside metrics/) to every table.
"""
import glob
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import evaluate as ev
from . import train
from .config import DRIVE_ROOT
from .features import CALENDAR, HORIZONS, LAG_GAP, ZONE, feature_columns

# categorical slots in fixed order (dataviz reference palette, light mode); baselines stay gray
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GRAY, LIGHT_GRAY, INK = "#8a8985", "#c3c2b7", "#0b0b0b"
WEATHER_COLOR = {"none": GRAY, "fc24": BLUE, "fc24p": AQUA, "an_t": ORANGE}
BASELINE_COLOR = {"persistence": ORANGE, "seasonal_naive": AQUA, "four_week_avg": YELLOW}

LABELS = {"hgb2": "HGB round 2", "hgb": "HGB round 1", "rf": "sklearn RF", "mllib_gbt": "MLlib GBT",
          "mllib_rf": "MLlib RF", "persistence": "Persistence", "seasonal_naive": "Seasonal naive",
          "four_week_avg": "Four-week avg"}
WEATHER_LABELS = {"fc24": "forecast 24 h earlier", "fc24p": "precipitation forecast only", "none": "no weather",
                  "an_t": "observed (upper bound)", "an_o1": "observed at origin", "an_o4": "observed at origin"}
WEATHER_SHORT = {"none": "no weather", "fc24": "forecast", "fc24p": "precipitation forecast", "an_t": "observed"}
WEATHER_STORY = {"fc24": ("用 24 小时前的预报天气", "预报天气", "预报版"), "fc24p": ("只用 24 小时前的降水预报", "降水预报", "降水版")}
COUNT_WORDS = {2: "two", 3: "three", 4: "four"}
HORIZON_LABELS = {1: "15 min ahead", 4: "1 h ahead", 96: "1 day ahead"}
BASELINES = tuple(train.BASELINES[96])

MAIN = {"weather": "fc24", "versions": ("none", "fc24", "an_t"), "predictions": None, "figures": "model_showcase",
        "extra_metrics": None}

FEATURE_NOTES = {
    "zone_id": "上车区（61 个取值，按类别处理）",
    "slot_of_day": "一天中的第几个 15 分钟（0–95）",
    "dow": "星期几（1 = 周一 … 7 = 周日）",
    "month": "月份",
    "is_weekend": "是否周末",
    "is_holiday": "是否联邦假日（含调休日）",
    "is_pre_holiday": "是否假日前一天",
    "special_day": "具体哪个节日 / 活动日（none = 普通日）",
    "lag_1": "15 分钟前的上车量", "lag_2": "30 分钟前", "lag_3": "45 分钟前", "lag_4": "1 小时前",
    "mean_l1_4": "前 1 小时 4 格的平均", "mean_l4_15": "1–4 小时前 12 格的平均",
    "lag_96": "昨天同一时段", "lag_192": "前天同一时段",
    "mean_d1_7": "过去 7 天同一时段的平均", "sum_l96_191": "起点前 24 小时的总量",
    "mean_l96_100": "昨天同一时段及之前 4 格的平均",
    "lag_672": "上周同一时段", "mean_w1_4": "过去 4 周同一时段的平均",
    "std_w1_4": "过去 4 周同一时段的标准差", "weeks_available": "过去 4 周里有几周有数据",
    "precip_fc24_6h": "到目标小时为止 6 小时的预报降水总量（mm）",
}
WEATHER_NOTES = {"temperature_2m": "气温（°C）", "precipitation": "降水（mm/h）", "wind_speed_10m": "10 m 风速（km/h）",
                 "is_rain": "是否下雨（降水 > 0）", "is_snow": "是否下雪（降水 > 0 且气温 ≤ 1 °C）"}
WEATHER_SOURCE_NOTES = {"fc24": "24 小时前的预报", "an_t": "目标小时的近实况", "an_o1": "起点小时的近实况",
                        "an_o4": "起点小时的近实况"}


def show(fig, name, trial=False, save=True):
    """Display a chart and keep a PNG copy in figures/model_showcase/ for the report."""
    if save:
        d = os.path.join(ev.out_dir("figures", trial), MAIN["figures"])
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


def style():
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8,
                         "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.titlesize": 12, "axes.titleweight": "bold",
                         "legend.frameon": False, "lines.linewidth": 2})


# --- what was trained ----------------------------------------------------------------------------
def main_kind(trial=False):
    """The reported h = 96 model: hgb2 if round 2 was adopted on 2024 validation, otherwise hgb."""
    r2 = train.load_locks(trial).get("round2_h96")
    return "hgb2" if r2 and r2.get("adopted") else "hgb"


def main_weather(h=96):
    return MAIN["weather"] if h == 96 else train.weather_label(h, "default")


def main_name(trial=False, h=96):
    """Folder name under models/h<h>/ of the main model at horizon h."""
    return f"{main_kind(trial) if h == 96 else 'hgb'}_{main_weather(h)}"


def load_metrics(name, trial=False):
    """metrics/<name>.csv plus the main model's own rows when they are kept elsewhere (MAIN['extra_metrics'])."""
    m = ev.load_metrics(name, trial)
    if MAIN["extra_metrics"]:
        m = pd.concat([m, MAIN["extra_metrics"](name, trial)], ignore_index=True)
    return m


def model_infos(trial=False):
    out = {}
    for p in sorted(glob.glob(os.path.join(ev.out_dir("models", trial), "h*", "*", "params.json"))):
        with open(p, encoding="utf-8") as f:
            info = json.load(f)
        out[(info["horizon"], os.path.basename(os.path.dirname(p)))] = info
    return out


def model_cards(trial=False):
    """One row per final (2025-tested) model: settings, training size and time, 2024 validation and 2025 test."""
    val = ev.summary("validation", trial, metrics=load_metrics("validation", trial))
    runs = pd.read_csv(train.final_log_path(trial)).set_index(["horizon", "name"])
    rows = []
    for (h, name), info in model_infos(trial).items():
        key = (h, info["model"], info["weather_source"])
        v = val.loc[key] if key in val.index else pd.Series(dtype=float)
        cv = v.get("mae_cv_mean", np.nan)
        fixed, params = info.get("fixed", {}), info["params"]
        cap = fixed.get("max_iter") or fixed.get("n_estimators") or params.get("maxIter") or params.get("numTrees")
        rows.append({"horizon": h, "name": name, "model": info["model"], "weather": info["weather_source"],
                     "config": info["config"], "params": json.dumps(params),
                     "loss": fixed.get("loss", info.get("loss")), "max_iter / trees": cap,
                     # sklearn RF logs n_iter 0: all of its trees are used
                     "iters_used": int(runs.loc[(h, name), "n_iter"]) or cap if (h, name) in runs.index else info.get("n_iter"),
                     "n_features": len(info["features"]), "n_train": info["n_train"], "n_test": info["n_test"],
                     "fit_minutes": round(info["seconds_fit"] / 60, 1),
                     "val_mae": round(float(cv if pd.notna(cv) else v.get("mae_fold1", np.nan)), 4),
                     "val_basis": "2024 4-fold mean" if pd.notna(cv) else "2024 fold 1",
                     "test_mae": round(info["test_mae"], 4), "test_rmse": round(info["test_rmse"], 4)})
    return pd.DataFrame(rows).sort_values(["horizon", "test_mae"]).reset_index(drop=True)


def feature_group(c):
    if c in ZONE:
        return "zone"
    if c in CALENDAR:
        return "calendar"
    if c in LAG_GAP:
        g = LAG_GAP[c]
        return "recent lags" if g < 96 else "daily lags" if g < 672 else "weekly lags"
    return "weather"


def feature_note(c):
    if c in FEATURE_NOTES:
        return FEATURE_NOTES[c]
    for v, note in WEATHER_NOTES.items():
        if c.startswith(v + "_"):
            return f"{note}，{WEATHER_SOURCE_NOTES.get(c[len(v) + 1:], c[len(v) + 1:])}"
    return ""


def feature_table(h=96, weather="default"):
    cols = feature_columns(h, weather)
    return pd.DataFrame({"feature": cols, "group": [feature_group(c) for c in cols],
                         "gap_slots": [LAG_GAP.get(c) for c in cols], "说明": [feature_note(c) for c in cols]})


# --- data ----------------------------------------------------------------------------------------
def load_2025(zones=None):
    """2025 rows of the feature table with every column any saved model or baseline uses."""
    cols = ["n_uber", "n_lyft"]
    for h in HORIZONS:
        cols += feature_columns(h) + list(train.BASELINES[h].values())
    cols += feature_columns(96, "an_t")
    root = os.path.join(DRIVE_ROOT, "features", "zone_15min", "year=2025")
    df = ev.load_frame(list(dict.fromkeys(cols)), zones, root=root)
    df["bin_start"] = _naive(df["bin_start"])
    df["_k"] = df.groupby(["zone_id", "bin_start"], observed=True).cumcount()   # the repeated DST hour
    return df


def _naive(s):
    return s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s


def predictions_path(trial=False):
    if MAIN["predictions"]:
        return MAIN["predictions"](trial)
    return (os.path.join(ev.out_dir("predictions", trial), "predictions_2025.parquet") if trial
            else os.path.join(DRIVE_ROOT, "features", "predictions_2025.parquet"))


def load_predictions(trial=False, horizon=96, zones=None):
    f = [("horizon", "=", horizon)] + ([("zone_id", "in", list(zones))] if zones else [])
    p = pd.read_parquet(predictions_path(trial), filters=f)
    p["bin_start"] = _naive(p["bin_start"])
    p["_k"] = p.groupby(["zone_id", "bin_start"]).cumcount()
    return p.dropna(axis=1, how="all")          # drop the columns of models at other horizons


def zone_names():
    from .weather import load_points
    try:
        return load_points().set_index("zone_id")["zone"].to_dict()
    except FileNotFoundError:
        return {}


# --- saved models --------------------------------------------------------------------------------
_MODELS = {}


def load_model(h, name, trial=False):
    """(fitted sklearn model or None for MLlib, params.json) of models/h<h>/<name>, cached."""
    key = (h, name, trial)
    if key not in _MODELS:
        d = os.path.join(ev.out_dir("models", trial), f"h{h}", name)
        with open(os.path.join(d, "params.json"), encoding="utf-8") as f:
            info = json.load(f)
        p = os.path.join(d, "model.joblib")
        _MODELS[key] = (joblib.load(p) if os.path.exists(p) else None, info)
    return _MODELS[key]


def predict(h, name, rows, trial=False):
    m, info = load_model(h, name, trial)
    return np.asarray(m.predict(train._X(rows, info["features"], info["model"])), dtype="float64")


# --- charts: overall ------------------------------------------------------------------------------
def _bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_width()), (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)


def test_table(trial=False, h=96):
    """2025 test MAE / RMSE at horizon h: models with their default weather, baselines (weather none)."""
    t = ev.summary("test", trial, metrics=load_metrics("test", trial)).reset_index()
    t = t[t["horizon"] == h]
    t = t[t["weather_source"].isin({train.weather_label(h, "default"), main_weather(h)}) | t["model"].isin(BASELINES)]
    return t[["model", "weather_source", "mae_test", "rmse_test"]].sort_values("mae_test").reset_index(drop=True)


def plot_test_overview(trial=False, h=96):
    """Horizontal bars, best on top: every model and baseline on the same 2025 rows."""
    t = test_table(trial, h).iloc[::-1]
    names = [LABELS.get(m, m) + (f" ({WEATHER_LABELS[w]})" if w != train.weather_label(h, "default") and m not in BASELINES else "")
             for m, w in zip(t["model"], t["weather_source"])]
    colors = [GRAY if m in BASELINES else BLUE for m in t["model"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(t) + 1.6), sharey=True)
    for ax, col, title in zip(axes, ("mae_test", "rmse_test"), ("MAE (pickups per 15 min)", "RMSE")):
        bars = ax.barh(names, t[col], color=colors, height=0.66)
        _bar_labels(ax, bars)
        ax.set_title(f"2025 test {title}, {HORIZON_LABELS[h]}")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlim(0, t[col].max() * 1.15)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GRAY)],
               labels=["trained model", "baseline"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return fig


def plot_horizons(trial=False):
    """Main model of each horizon against the three baselines, 2025 MAE."""
    t = ev.summary("test", trial, metrics=load_metrics("test", trial)).reset_index()
    kind = main_kind(trial)
    series = [("model", BLUE)] + [(b, BASELINE_COLOR[b]) for b in BASELINES]
    x = np.arange(len(HORIZONS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for j, (s, color) in enumerate(series):
        vals = []
        for h in HORIZONS:
            if s == "model":
                m = kind if h == 96 else "hgb"
                r = t[(t.horizon == h) & (t.model == m) & (t.weather_source == main_weather(h))]
            else:
                r = t[(t.horizon == h) & (t.model == s)]
            vals.append(float(r["mae_test"].iloc[0]) if len(r) else np.nan)
        lab = (("HGB (round 2 at 1 day)" if kind == "hgb2" else "HGB") if MAIN["weather"] == "fc24" else
               f"HGB ({'round 2, ' if kind == 'hgb2' else ''}{WEATHER_LABELS[MAIN['weather']]} at 1 day)")
        bars = ax.bar(x + (j - 1.5) * w, vals, w * 0.92, color=color, label=lab if s == "model" else LABELS[s])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [HORIZON_LABELS[h] for h in HORIZONS])
    ax.set_ylabel("2025 MAE (pickups per 15 min)")
    ax.set_title("2025 MAE by forecast horizon: main model and the three baselines")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig


def plot_cv_vs_test(trial=False, h=96):
    """Per-fold 2024 validation MAE and the 2025 test MAE: is the model stable across weeks and years?"""
    v = load_metrics("validation", trial)
    t = load_metrics("test", trial)
    kind = main_kind(trial)
    wl = main_weather(h)
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = ["fold0", "fold1", "fold2", "fold3", "test"]
    for m, color, wsrc in [(kind, BLUE, wl)] + [(b, BASELINE_COLOR[b], "none") for b in BASELINES]:
        sel = pd.concat([v, t])
        sel = sel[(sel.model == m) & (sel.horizon == h) & (sel.weather_source == wsrc) & (sel.group_type == "all")]
        y = [sel.loc[sel.split == s, "mae"].mean() if (sel.split == s).any() else np.nan for s in xs]
        ax.plot(range(5), y, marker="o", markersize=7, color=color, label=LABELS[m])
        ax.annotate(f"{y[-1]:.2f}", (4, y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(range(5), ["2024 fold 0", "fold 1", "fold 2", "fold 3", "2025 test"])
    ax.axvline(3.5, color=LIGHT_GRAY, lw=1, ls="--")
    ax.set_ylabel("MAE")
    ax.set_title(f"Validation folds vs the 2025 test, {HORIZON_LABELS[h]}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1))
    fig.tight_layout()
    return fig


# --- charts: weather ------------------------------------------------------------------------------
def weather_table(trial=False, kind=None, h=96):
    """MAE / RMSE of the weather versions on the rows where the forecast exists (same rows)."""
    kind = kind or main_kind(trial)
    v = load_metrics("validation", trial)
    t = load_metrics("test", trial)
    m = pd.concat([v[v.split == "cv_mean"], t])
    m = m[(m.model == kind) & (m.horizon == h) & (m.group_type == "fc24_available") & (m.group_value == "1")]
    out = m.pivot_table(index="weather_source", columns="split", values=["mae", "rmse"])
    out.columns = [f"{a}_{'2024cv' if b == 'cv_mean' else '2025'}" for a, b in out.columns]
    out = out.reindex([w for w in MAIN["versions"] if w in out.index])
    if "none" in out.index:
        for c in [c for c in out.columns if c.startswith("mae")]:
            out[c.replace("mae", "mae_vs_none_%")] = (100 * (out[c] / out.loc["none", c] - 1)).round(2)
    return out.round(4)


def weather_by_condition(trial=False, kind=None, h=96):
    """2025 MAE of the weather versions by the observed weather in the target hour (all 2025 rows)."""
    kind = kind or main_kind(trial)
    t = load_metrics("test", trial)
    t = t[(t.model == kind) & (t.horizon == h) & (t.group_type == "weather")]
    out = t.pivot_table(index="group_value", columns="weather_source", values="mae")
    out = out[[w for w in MAIN["versions"] if w in out.columns]].reindex(["dry", "rain", "snow"]).dropna(how="all")
    out["rows"] = t.drop_duplicates("group_value").set_index("group_value")["n_rows"].reindex(out.index)
    if "none" in out:
        for w in MAIN["versions"][1:]:
            if w in out:
                out[f"{w}_vs_none_%"] = 100 * (out[w] / out["none"] - 1)
    return out.round(3)


def plot_weather(trial=False, kind=None, h=96):
    """Left: the weather versions on the same rows (2024 CV and 2025), as dots because the gaps are
    about 1% of MAE. Right: 2025 MAE by the observed weather in the target hour (bars from zero)."""
    kind = kind or main_kind(trial)
    wt = weather_table(trial, kind, h)
    t = load_metrics("test", trial)
    t = t[(t.model == kind) & (t.horizon == h) & (t.group_type == "weather")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ticks, names = [], []
    for si, (col, sname) in enumerate((("mae_2024cv", "2024 CV"), ("mae_2025", "2025 test"))):
        if col not in wt.columns:
            continue
        for j, ws in enumerate(wt.index):
            yy = si * (len(wt) + 1) + j
            v = wt.loc[ws, col]
            ax.scatter([v], [yy], s=80, color=WEATHER_COLOR[ws], edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{v:.3f}", (v, yy), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
            ticks.append(yy)
            names.append(f"{sname} · {WEATHER_LABELS[ws]}")
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    vals = wt[[c for c in ("mae_2024cv", "mae_2025") if c in wt.columns]].values
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = max(hi - lo, 0.01)
    ax.set_xlim(lo - pad * 0.3, hi + pad * 0.6)
    ax.set_xlabel("MAE on rows with a forecast (axis zoomed)")
    ax.set_title(f"{LABELS[kind]}: {COUNT_WORDS.get(len(wt), len(wt))} weather versions, same rows")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax = axes[1]
    conds = [c for c in ("dry", "rain", "snow") if c in set(t.group_value)]
    versions = [w_ for w_ in MAIN["versions"] if w_ in set(t.weather_source)]
    w = 0.8 / max(len(versions), 1)
    for j, ws in enumerate(versions):
        r = t[t.weather_source == ws].set_index("group_value").reindex(conds)
        ax.bar(np.arange(len(conds)) + (j - (len(versions) - 1) / 2) * w, r["mae"], w * 0.92,
               color=WEATHER_COLOR[ws], label=WEATHER_LABELS[ws])
    n = t.drop_duplicates("group_value").set_index("group_value").reindex(conds)["n_rows"]
    ax.set_xticks(range(len(conds)), [f"{c}\n({int(k):,} rows)" for c, k in zip(conds, n)])
    ax.set_ylabel("2025 MAE")
    ax.set_title("2025 MAE by observed weather in the target hour")
    if len(versions) > 3:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    else:
        ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


# --- charts: where the model errs -------------------------------------------------------------------
def plot_by_hour(df, pred, trial=False):
    """Top: 2025 MAE by hour of day for the main model and the four-week baseline. Bottom: mean demand."""
    name = main_name(trial)
    j = _join(df[["zone_id", "bin_start", "_k", "y", "g_hour"]], pred, [f"y_pred_{name}", "y_pred_four_week_avg"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for col, color, lab in ((f"y_pred_{name}", BLUE, LABELS[main_kind(trial)]),
                            ("y_pred_four_week_avg", YELLOW, LABELS["four_week_avg"])):
        e = (j[col] - j["y"]).abs().groupby(j["g_hour"]).mean()
        a1.plot(e.index, e.values, marker="o", markersize=5, color=color, label=lab)
    a1.set_ylabel("MAE")
    a1.set_title("2025 error by hour of day (1 day ahead)")
    a1.legend(loc="upper left")
    m = j.groupby("g_hour")["y"].mean()
    a2.bar(m.index, m.values, color=LIGHT_GRAY, width=0.8)
    a2.set_ylabel("mean pickups")
    a2.set_xlabel("hour of day (local)")
    a2.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    return fig


def plot_groups(trial=False, group_type="day_type"):
    """2025 MAE by one metric group (day_type, dow, month) for the main model, MLlib GBT and the baselines."""
    t = load_metrics("test", trial)
    kind = main_kind(trial)
    series = [(kind, MAIN["weather"], BLUE), ("mllib_gbt", "fc24", VIOLET)] + [(b, "none", BASELINE_COLOR[b]) for b in BASELINES]
    t = t[(t.horizon == 96) & (t.group_type == group_type)]
    order = {"day_type": ["normal", "pre_holiday", "holiday", "event"]}.get(group_type)
    vals = sorted(set(t.group_value), key=lambda v: order.index(v) if order else float(v))
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(series)
    for j, (m, ws, color) in enumerate(series):
        r = t[(t.model == m) & (t.weather_source == ws)].set_index("group_value").reindex(vals)
        if r["mae"].notna().any():
            ax.bar(np.arange(len(vals)) + (j - (len(series) - 1) / 2) * w, r["mae"], w * 0.92, color=color, label=LABELS[m])
    n = t[t.model == kind].drop_duplicates("group_value").set_index("group_value").reindex(vals)["n_rows"]
    ax.set_xticks(range(len(vals)), [f"{v}\n({int(k):,} rows)" for v, k in zip(vals, n)] if group_type == "day_type"
                  else [str(int(float(v))) for v in vals])
    ax.set_ylabel("2025 MAE")
    ax.set_title(f"2025 MAE by {group_type.replace('_', ' ')} (1 day ahead)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
    fig.tight_layout()
    return fig


def zone_table(df, pred, trial=False):
    name = f"y_pred_{main_name(trial)}"
    j = _join(df[["zone_id", "bin_start", "_k", "y"]], pred, [name, "y_pred_four_week_avg"])
    j["ae"] = (j[name] - j["y"]).abs()
    j["ae_base"] = (j["y_pred_four_week_avg"] - j["y"]).abs()
    z = j.groupby("zone_id", observed=True).agg(mean_y=("y", "mean"), mae=("ae", "mean"), mae_base=("ae_base", "mean"))
    z["relative_mae"] = z["mae"] / z["mean_y"]
    z["vs_baseline_%"] = 100 * (z["mae"] / z["mae_base"] - 1)
    names = zone_names()
    z.insert(0, "zone", [names.get(int(i), "") for i in z.index])
    return z.round(3).sort_values("mae", ascending=False)


def plot_zones(z):
    """Each dot is a zone: busier zones have larger absolute error but smaller relative error."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, col, title in ((axes[0], "mae", "MAE"), (axes[1], "relative_mae", "MAE / mean pickups")):
        ax.scatter(z["mean_y"], z[col], s=40, color=BLUE, edgecolor="white", linewidth=1.5)
        for zid, r in z.sort_values(col, ascending=False).head(4).iterrows():
            ax.annotate(r["zone"] or str(zid), (r["mean_y"], r[col]), xytext=(5, 3), textcoords="offset points", fontsize=8)
        ax.set_xlabel("mean pickups per 15 min in the zone (2025)")
        ax.set_ylabel(title)
        ax.set_title(f"2025 {title} per zone ({len(z)} zones)")
        ax.grid(axis="x", visible=True)
    fig.tight_layout()
    return fig


def plot_actual_vs_pred(df, pred, trial=False):
    """Density of (actual, predicted) over all 2025 rows; the diagonal is a perfect forecast."""
    name = f"y_pred_{main_name(trial)}"
    j = _join(df[["zone_id", "bin_start", "_k", "y"]], pred, [name])
    top = float(np.nanpercentile(j["y"], 99.9))
    fig, ax = plt.subplots(figsize=(5.6, 5))
    hb = ax.hexbin(j["y"], j[name], gridsize=60, extent=(0, top, 0, top), bins="log", cmap="Blues", mincnt=1)
    ax.plot([0, top], [0, top], color=ORANGE, lw=1.5, label="perfect forecast")
    fig.colorbar(hb, ax=ax, label="rows (log scale)")
    ax.set_xlabel("actual pickups")
    ax.set_ylabel("predicted pickups")
    ax.set_title("2025: predicted vs actual (1 day ahead)")
    ax.grid(False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def win_rate(df, pred, trial=False):
    """Share of 2025 rows where the main model is closer to the truth than each baseline (ties = equally close)."""
    name = f"y_pred_{main_name(trial)}"
    cols = [name] + [f"y_pred_{b}" for b in BASELINES]
    j = _join(df[["zone_id", "bin_start", "_k", "y"]], pred, cols)
    e = (j[name] - j["y"]).abs()
    rows = []
    for b in BASELINES:
        eb = (j[f"y_pred_{b}"] - j["y"]).abs()
        ok = eb.notna() & e.notna()
        d = (e[ok] - eb[ok]).round(6)
        rows.append({"baseline": LABELS[b], "model_closer_%": round(100 * (d < 0).mean(), 1),
                     "tie_%": round(100 * (d == 0).mean(), 1), "baseline_closer_%": round(100 * (d > 0).mean(), 1),
                     "rows": int(ok.sum())})
    return pd.DataFrame(rows)


def plot_week(df, pred, zone, start, trial=False, days=7):
    """One zone, one stretch of 2025: actual against the main model and the four-week baseline."""
    name = f"y_pred_{main_name(trial)}"
    s = pd.Timestamp(start)
    d = df[(df.zone_id == zone) & (df.bin_start >= s) & (df.bin_start < s + pd.Timedelta(days=days))]
    j = _join(d[["zone_id", "bin_start", "_k", "y"]], pred, [name, "y_pred_four_week_avg"]).sort_values("bin_start")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(j["bin_start"], j["y"], color=INK, lw=1.2, label="actual")
    ax.plot(j["bin_start"], j[name], color=BLUE, lw=1.6, label=LABELS[main_kind(trial)])
    ax.plot(j["bin_start"], j["y_pred_four_week_avg"], color=YELLOW, lw=1.4, ls="--", label=LABELS["four_week_avg"])
    zn = zone_names().get(int(zone), "")
    ax.set_title(f"Zone {zone} {zn}: {s:%Y-%m-%d} + {days} days, 15-min pickups (1 day ahead)")
    ax.set_ylabel("pickups per 15 min")
    ax.legend(ncol=3, loc="upper left")
    fig.tight_layout()
    return fig


def _join(left, pred, cols):
    """left rows (zone_id, bin_start, _k, ...) with the stored 2025 predictions in cols; _k keeps the repeated DST hour apart."""
    have = [c for c in cols if c in pred.columns]
    r = pred[["zone_id", "bin_start", "_k"] + have].rename(columns={"zone_id": "_z"})
    out = left.assign(_z=left["zone_id"].astype(int)).merge(r, on=["_z", "bin_start", "_k"], how="left")
    for c in set(cols) - set(have):          # a model that was not run (e.g. TRIAL without 06) stays empty
        out[c] = np.nan
    return out.drop(columns="_z")


# --- charts: inside the main model --------------------------------------------------------------------
def plot_learning_curve(trial=False, h=96):
    """HGB loss per boosting iteration on its training rows and on the 10% early-stopping holdout."""
    kind = main_kind(trial) if h == 96 else "hgb"
    m, info = load_model(h, main_name(trial, h), trial)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    tr, va = -np.asarray(m.train_score_), -np.asarray(m.validation_score_)
    it = np.arange(1, len(tr) + 1)
    ax.plot(it, tr, color=BLUE, label="training rows (90%)")
    ax.plot(it, va, color=ORANGE, label="early-stopping holdout (10%)")
    # log x and a y range without the first few trees, so the slow late gains stay visible
    ax.set_xscale("log")
    lo, hi = min(tr.min(), va.min()), max(tr[min(10, len(tr) - 1):].max(), va[min(10, len(va) - 1):].max())
    ax.set_ylim(lo - (hi - lo) * 0.05, hi)
    ax.set_xlabel("boosting iteration (trees, log scale)")
    ax.set_ylabel("Poisson loss (lower is better;\nconstant term dropped)")
    ax.set_title(f"{LABELS[kind]}, {HORIZON_LABELS[h]}: {m.n_iter_} trees, cap {info['fixed']['max_iter']}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def group_importance(df, trial=False, h=96, n=20_000, repeats=3, seed=0):
    """Permutation importance by feature group on a random sample of 2025: shuffle a whole group's columns
    together (rows stay intact inside the group) and record how much MAE rises."""
    kind = main_kind(trial) if h == 96 else "hgb"
    m, info = load_model(h, main_name(trial, h), trial)
    cols = info["features"]
    s = df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)
    X = train._X(s, cols, kind)
    base = np.abs(m.predict(X) - s["y"].values).mean()
    rng = np.random.default_rng(seed)
    groups = {}
    for c in cols:
        groups.setdefault(feature_group(c), []).append(c)
    rows = []
    for g, gc in groups.items():
        inc = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for c in gc:                           # one permutation per group: the group's columns move together
                Xp[c] = X[c].iloc[perm].values
            inc.append(np.abs(m.predict(Xp) - s["y"].values).mean() - base)
        rows.append({"group": g, "n_columns": len(gc), "columns": ", ".join(gc),
                     "mae_increase": round(float(np.mean(inc)), 4), "increase_%": round(100 * float(np.mean(inc)) / base, 1)})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True), base


def plot_importance(imp, base):
    t = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.4))
    bars = ax.barh(t["group"], t["mae_increase"], color=BLUE, height=0.62)
    for b, pct in zip(bars, t["increase_%"]):
        ax.annotate(f"+{b.get_width():.2f} ({pct:+.0f}%)", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel(f"MAE increase when the group is shuffled (sample MAE {base:.2f})")
    ax.set_title("Which kinds of input the model relies on")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, t["mae_increase"].max() * 1.3)
    fig.tight_layout()
    return fig


# --- one random 2025 record -------------------------------------------------------------------------
def pick_record(df, seed=None, zone=None, bin_start=None, need_forecast=True, min_y=None):
    """Index of one 2025 row. seed=None draws a new seed (printed, so the same record can be shown again)."""
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 1_000_000)
    c = df
    if need_forecast:                 # the forecast weather is missing for 462 hours; skip those for the comparison
        c = c[c["g_fc24"] == 1]
    if zone is not None:
        c = c[c["zone_id"] == zone]
    if bin_start is not None:
        c = c[c["bin_start"] == pd.Timestamp(bin_start)]
    if min_y is not None:
        c = c[c["y"] >= min_y]
    if c.empty:
        raise ValueError("no 2025 row matches the filters")
    return int(c.sample(1, random_state=seed).index[0]), seed


def record_card(df, i):
    r = df.loc[i]
    zn = zone_names().get(int(r["zone_id"]), "")
    return pd.Series({"zone": f"{int(r['zone_id'])} {zn}", "15-min slot (local)": f"{r['bin_start']:%Y-%m-%d %H:%M} – {r['bin_start'] + pd.Timedelta(minutes=15):%H:%M}",
                      "weekday": r["bin_start"].strftime("%A"), "day_type": r["day_type"], "special_day": r["special_day"],
                      "actual pickups (y)": int(r["y"]), "  of which Uber": int(r["n_uber"]), "  of which Lyft": int(r["n_lyft"])},
                     name="record")


def record_inputs(df, i, trial=False, h=96):
    """The exact input row the main model sees for this record, with what each column means."""
    _, info = load_model(h, main_name(trial, h), trial)
    t = feature_table(h)
    t = t[t["feature"].isin(info["features"])].copy()
    t.insert(2, "value", [df.loc[i, c] for c in t["feature"]])
    return t.reset_index(drop=True)


def record_weather(df, i):
    """The weather the forecast model saw (fc24) next to what was later observed (an_t)."""
    rows = []
    for v in ("temperature_2m", "precipitation", "wind_speed_10m", "is_rain", "is_snow"):
        rows.append({"variable": v, "说明": WEATHER_NOTES[v], "forecast 24 h earlier (fc24)": df.loc[i, f"{v}_fc24"],
                     "observed (an_t)": df.loc[i, f"{v}_an_t"]})
    rows.append({"variable": "precip_fc24_6h", "说明": FEATURE_NOTES["precip_fc24_6h"],
                 "forecast 24 h earlier (fc24)": df.loc[i, "precip_fc24_6h"], "observed (an_t)": np.nan})
    return pd.DataFrame(rows)


def record_predictions(df, i, pred, trial=False):
    """Every saved model and every baseline on this one record: prediction, error, and gap to the four-week baseline.
    sklearn models are run live on the input row; MLlib models (Spark) come from the stored 2025 predictions.
    `stored` is the value saved at test time, so the live run can be checked against it."""
    row = df.loc[[i]]
    y = float(row["y"].iloc[0])
    z, b, k = int(row["zone_id"].iloc[0]), row["bin_start"].iloc[0], int(row["_k"].iloc[0])
    stored = {}
    for h, p in pred.items():
        hit = p[(p["zone_id"] == z) & (p["bin_start"] == b) & (p["_k"] == k)]
        stored[h] = hit.iloc[0] if len(hit) else pd.Series(dtype=float)
    rows = []
    for (h, name), info in model_infos(trial).items():
        m, _ = load_model(h, name, trial)
        st = float(stored.get(h, pd.Series(dtype=float)).get(f"y_pred_{name}", np.nan))
        rows.append({"horizon": HORIZON_LABELS[h], "h": h, "kind": "model", "name": name,
                     "model": LABELS.get(info["model"], info["model"]),
                     "weather": WEATHER_LABELS.get(info["weather_source"], info["weather_source"]),
                     "prediction": float(predict(h, name, row, trial)[0]) if m is not None else st,
                     "source": "live" if m is not None else "stored (Spark model)", "stored": st})
    for h in HORIZONS:
        for name, col in train.BASELINES[h].items():
            rows.append({"horizon": HORIZON_LABELS[h], "h": h, "kind": "baseline", "name": name, "model": LABELS[name],
                         "weather": "-", "prediction": float(row[col].iloc[0]), "source": f"column {col}",
                         "stored": float(stored.get(h, pd.Series(dtype=float)).get(f"y_pred_{name}", np.nan))})
    t = pd.DataFrame(rows)
    t["actual"] = y
    t["error"] = t["prediction"] - y
    t["abs_error"] = t["error"].abs()
    base = t[t["name"] == "four_week_avg"].set_index("h")["abs_error"]
    t["closer_than_4wk_by"] = t["h"].map(base) - t["abs_error"]
    return t.sort_values(["h", "kind", "abs_error"], ascending=[False, False, True]).reset_index(drop=True).round(3)


def record_day(df, i, trial=False):
    """The record's zone and day: actual and the main model with each weather version, all 96 slots."""
    r = df.loc[i]
    day = r["bin_start"].normalize()
    d = df[(df.zone_id == r["zone_id"]) & (df.bin_start >= day) & (df.bin_start < day + pd.Timedelta(days=1))].copy()
    kind = main_kind(trial)
    for ws in MAIN["versions"]:
        name = f"{kind}_{ws}"
        if (96, name) in model_infos(trial):
            d[name] = predict(96, name, d, trial)
    return d.sort_values("bin_start")


def plot_record(df, i, tab, trial=False):
    """Left: every prediction for this record against the truth. Right: the whole day in that zone."""
    r = df.loc[i]
    y = float(r["y"])
    kind = main_kind(trial)
    t = tab[tab.h == 96].iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(t) + 1.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    names = [f"{m} · {w}" if k == "model" else m for m, w, k in zip(t["model"], t["weather"], t["kind"])]
    colors = [LIGHT_GRAY if k == "baseline" else WEATHER_COLOR[n[len(kind) + 1:]] if n.startswith(kind + "_") else VIOLET
              for n, k in zip(t["name"], t["kind"])]
    bars = ax.barh(names, t["prediction"], color=colors, height=0.62)
    _bar_labels(ax, bars, "{:.1f}")
    ax.axvline(y, color=INK, lw=1.6, ls="--")
    ax.annotate(f"actual {int(y)}", (y, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -10),
                textcoords="offset points", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(t["prediction"].max(), y) * 1.25 + 0.5)
    ax.set_title("1 day ahead: every model and baseline on this record")
    vs = MAIN["versions"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [WEATHER_COLOR[v] for v in vs] + [VIOLET, LIGHT_GRAY]]
    ax.legend(handles, [f"{LABELS[kind]}, {WEATHER_SHORT[v]}" for v in vs] + ["other models", "baselines"],
              loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=3 if len(vs) <= 3 else 2, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax = axes[1]
    d = record_day(df, i, trial)
    ax.plot(d["bin_start"], d["y"], color=INK, lw=1.3, label="actual")
    for ws in MAIN["versions"]:
        name = f"{kind}_{ws}"
        if name in d:
            ax.plot(d["bin_start"], d[name], color=WEATHER_COLOR[ws], lw=1.6 if ws == MAIN["weather"] else 1.2,
                    ls="-" if ws == MAIN["weather"] else "--", label=f"{LABELS[kind]}, {WEATHER_LABELS[ws]}")
    ax.plot(d["bin_start"], d["mean_w1_4"], color=YELLOW, lw=1.2, ls=":", label=LABELS["four_week_avg"])
    ax.axvline(r["bin_start"], color=RED, lw=1, alpha=0.7)
    ax.scatter([r["bin_start"]], [y], s=60, color=RED, zorder=5, edgecolor="white", linewidth=2, label="this record")
    ax.set_title(f"Zone {int(r['zone_id'])}, {r['bin_start']:%a %Y-%m-%d}: the whole day")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_ylabel("pickups per 15 min")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.tight_layout()
    return fig


def record_story(df, i, tab, trial=False):
    """A few plain sentences about the record (Chinese, for the notebook output)."""
    kind = main_kind(trial)
    w = MAIN["weather"]
    y = int(df.loc[i, "y"])
    mp = tab[tab.kind == "model"].set_index("name")["prediction"]      # model names are unique across horizons
    p = {ws: mp[f"{kind}_{ws}"] for ws in MAIN["versions"] if f"{kind}_{ws}" in mp.index}
    b = tab[(tab.h == 96) & (tab.kind == "baseline")].set_index("name")["prediction"]
    out = [f"真实上车量 {y} 次。主模型（{LABELS[kind]}，{WEATHER_STORY[w][0]}）预测 {p.get(w, np.nan):.1f}，"
           f"误差 {p.get(w, np.nan) - y:+.1f}；四周平均基线给 {b.get('four_week_avg', np.nan):.1f}（误差 {b.get('four_week_avg', np.nan) - y:+.1f}），"
           f"上周同时段 {b.get('seasonal_naive', np.nan):.0f}，昨天同时段 {b.get('persistence', np.nan):.0f}。"]
    if {"none", w} <= set(p):
        out.append(f"天气的作用：不用天气预测 {p['none']:.1f}，加入{WEATHER_STORY[w][1]}后 {p[w]:.1f}（差 {p[w] - p['none']:+.2f}）"
                   + (f"；用全部预报天气列为 {p['fc24']:.1f}" if w != "fc24" and "fc24" in p else "")
                   + (f"；换成事后实况天气（上界）为 {p['an_t']:.1f}（与{WEATHER_STORY[w][2]}差 {p['an_t'] - p[w]:+.2f}）。" if "an_t" in p else "。"))
    near = tab[(tab.kind == "model") & (tab.h < 96)]
    if len(near):
        zh = {1: "提前 15 分钟", 4: "提前 1 小时"}
        out.append("同一时段换成更短时距的模型：" + "；".join(f"{zh[r.h]}的 HGB 预测 {r.prediction:.1f}（误差 {r.error:+.1f}）"
                                                  for r in near.sort_values("h").itertuples())
                   + "。全年平均是时距越短越准，单条记录不一定。")
    out.append("单条记录有偶然性；整体水平看前面 2025 全年的 MAE / RMSE 和胜率。")
    return "\n".join(out)
