"""Weather follow-up (notebooks in 11_weather_followup/, outputs under weather_followup/).

Step 0 (11a): why the h = 96 model with forecast weather
(fc24) is slightly worse on 2025 than the same model without weather. Read-only: it uses the saved 2025
predictions, the saved validation metrics and the feature table; nothing is retrained and no earlier result
file changes. Every table and figure goes to weather_followup/diagnosis/ (TRIAL: weather_followup/_trial/diagnosis/).

This looks at the 2025 test year after its results were known, so the report has to say so, and any model
change that follows (step 1) is adopted on 2024 cross-validation only, by a rule written before it runs.

Contribution of a group = sum over its rows of (|error with fc24| - |error without weather|); the groups'
contributions add up to the whole-year difference in total absolute error.

Step 1 (11b): the same locked round-2 HGB with only the precipitation part of the forecast weather. 11a found
the 2025 loss in cold January-February hours, where the model raised its predictions below 0 C after seeing
few cold days in 2024. Rule written in 11a before this ran: adopted only if its 2024 4-fold mean MAE is below
the locked hgb2 (full forecast weather) value; the decision is written once, before 2025 is scored, and 2025
is scored once and reported either way. Outputs go to weather_followup/precip_only/.
"""
import json
import os
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from . import evaluate as ev
from . import showcase as sc
from . import train
from .manifest import describe_runtime
from .config import DRIVE_ROOT
from .features import TEST_FOLD, WEATHER_VARS, feature_columns

H = 96
VERSIONS = ("none", "fc24", "an_t")
CONDITIONS = ["dry", "rain", "snow"]
NOVELTY_BANDS = [(-np.inf, 0, "below 2024 range"), (0, 1, "0-1%"), (1, 5, "1-5%"), (5, 25, "5-25%"),
                 (25, 75, "25-75%"), (75, 95, "75-95%"), (95, 99, "95-99%"), (99, 100, "99-100%"),
                 (100, np.inf, "above 2024 range")]


def out_dir(trial=False):
    d = os.path.join(DRIVE_ROOT, "weather_followup", *(["_trial"] if trial else []), "diagnosis")
    for sub in ("tables", "figures"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def save_table(df, name, trial=False):
    df.to_csv(os.path.join(out_dir(trial), "tables", f"{name}.csv"))
    return df


def show(fig, name, trial=False):
    fig.savefig(os.path.join(out_dir(trial), "figures", f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()


# --- data ----------------------------------------------------------------------------------------
def load_rows(zones=None):
    """Both years (excluded week dropped): every h = 96 model column plus both weather versions."""
    cols = list(dict.fromkeys(feature_columns(H) + feature_columns(H, "an_t") + ["mean_w1_4"]))
    df = ev.load_frame(cols, zones)
    df["bin_start"] = sc._naive(df["bin_start"])
    df["year"] = df["bin_start"].dt.year
    df["_k"] = df.groupby(["zone_id", "bin_start"], observed=True).cumcount()
    return df


def test_frame(df, trial=False, kind=None):
    """2025 rows with the three weather versions' predictions and absolute errors (ae_none, ae_fc24, ae_an_t)."""
    kind = kind or sc.main_kind(trial)
    t = df[df["fold"] == TEST_FOLD]
    cols = [f"y_pred_{kind}_{w}" for w in VERSIONS]
    t = sc._join(t, sc.load_predictions(trial, H), cols)
    for w in VERSIONS:
        t[f"ae_{w}"] = (t[f"y_pred_{kind}_{w}"] - t["y"]).abs()
    t["d_fc24"] = t["ae_fc24"] - t["ae_none"]
    t["d_an_t"] = t["ae_an_t"] - t["ae_none"]
    return t


# --- 1. where the gap comes from -------------------------------------------------------------------
def decompose(t, by):
    """Per group: rows, MAE of each version, change against no weather, and the group's share of the total gap."""
    g = t.groupby(by, observed=True)
    out = pd.DataFrame({"rows": g.size()})
    for w in VERSIONS:
        out[f"mae_{w}"] = g[f"ae_{w}"].mean()
    for w in ("fc24", "an_t"):
        out[f"{w}_vs_none_%"] = 100 * (out[f"mae_{w}"] / out["mae_none"] - 1)
        out[f"contrib_{w}"] = g[f"d_{w}"].sum()
    total = t["d_fc24"].sum()
    out["share_of_fc24_gap_%"] = 100 * out["contrib_fc24"] / total
    if out.index.dtype.kind == "f" and (out.index == out.index.round()).all():     # month / hour come back as float32
        out.index = out.index.astype(int)
    return out


def overall(t):
    r = {f"mae_{w}": float(t[f"ae_{w}"].mean()) for w in VERSIONS}
    r.update({"rows": len(t), "total_gap_fc24": float(t["d_fc24"].sum()), "total_gap_an_t": float(t["d_an_t"].sum())})
    return r


def cv_by_condition(trial=False, kind=None):
    """The same split by observed weather on the 2024 validation folds (from metrics/validation.csv).
    MAE is pooled over the 4 folds (weighted by rows), so it matches the 2025 table's definition."""
    kind = kind or sc.main_kind(trial)
    v = ev.load_metrics("validation", trial)
    v = v[(v.model == kind) & (v.horizon == H) & (v.group_type == "weather") & v.split.str.startswith("fold")]
    v = v.assign(ae_sum=v["mae"] * v["n_rows"])
    p = v.groupby(["group_value", "weather_source"]).agg(ae_sum=("ae_sum", "sum"), rows=("n_rows", "sum")).reset_index()
    out = p.pivot_table(index="group_value", columns="weather_source", values="ae_sum")
    rows = p.drop_duplicates("group_value").set_index("group_value")["rows"]
    res = pd.DataFrame({"rows": rows})
    for w in VERSIONS:
        if w in out:
            res[f"mae_{w}"] = out[w] / rows
    for w in ("fc24", "an_t"):
        if f"mae_{w}" in res:
            res[f"{w}_vs_none_%"] = 100 * (res[f"mae_{w}"] / res["mae_none"] - 1)
            res[f"contrib_{w}"] = out[w] - out["none"]
    res.index.name = "g_weather"
    return res.reindex([c for c in CONDITIONS if c in res.index])


def plot_conditions(cv, test):
    """MAE change against no weather by observed weather, 2024 validation vs 2025 test, for both weather versions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    x = np.arange(len(CONDITIONS))
    for ax, w, title in ((axes[0], "fc24", "forecast 24 h earlier"), (axes[1], "an_t", "observed (upper bound)")):
        for j, (tab, color, lab) in enumerate(((cv, sc.GRAY, "2024 validation (4 folds)"), (test, sc.BLUE, "2025 test"))):
            v = tab.reindex(CONDITIONS)[f"{w}_vs_none_%"]
            bars = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=color, label=lab)
            for b, val in zip(bars, v):
                if pd.notna(val):
                    ax.annotate(f"{val:+.1f}%", (b.get_x() + b.get_width() / 2, val), xytext=(0, 3 if val >= 0 else -11),
                                textcoords="offset points", ha="center", fontsize=8)
        n = test.reindex(CONDITIONS)["rows"]
        ax.set_xticks(x, [f"{c}\n(2025: {int(k):,} rows)" if pd.notna(k) else c for c, k in zip(CONDITIONS, n)])
        ax.axhline(0, color=sc.INK, lw=0.8)
        ax.set_title(f"MAE change vs no weather: {title}")
    axes[0].set_ylabel("% change in MAE (negative = weather helps)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.tight_layout()
    return fig


def plot_contrib(tab, label, title, rotate=False):
    """Each group's share of the 2025 gap (fc24 minus no weather, total absolute error); bars sum to the total."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    v = tab["contrib_fc24"]
    ax.bar([str(i) for i in v.index], v.values, color=[sc.ORANGE if x > 0 else sc.BLUE for x in v.values], width=0.75)
    ax.axhline(0, color=sc.INK, lw=0.8)
    ax.set_xlabel(label)
    ax.set_ylabel("extra total absolute error\n(fc24 minus no weather)")
    ax.set_title(title)
    if rotate:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=sc.ORANGE), plt.Rectangle((0, 0), 1, 1, color=sc.BLUE)],
              labels=["weather version worse", "weather version better"], loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


# --- 2. was 2025 weather different from 2024? ---------------------------------------------------------
def condition_counts(df):
    """Rows (15-min zone slots) per year with rain / snow, by each weather version's own flags."""
    rows = []
    for (y, ), g in df.groupby(["year"]):
        r = {"year": y, "rows": len(g)}
        for s in ("an_t", "fc24"):
            have = g[f"temperature_2m_{s}"].notna()
            r[f"rows_with_{s}"] = int(have.sum())
            for c in ("rain", "snow"):
                r[f"{c}_{s}"] = int((g[f"is_{c}_{s}"] == 1).sum())
                r[f"{c}_{s}_%"] = round(100 * r[f"{c}_{s}"] / max(have.sum(), 1), 2)
        rows.append(r)
    return pd.DataFrame(rows).set_index("year")


def forecast_skill(df):
    """How close the 24-h-earlier forecast is to the observed weather, per year and per year-month."""
    d = df[df["temperature_2m_fc24"].notna() & df["temperature_2m_an_t"].notna()]

    def stats(g):
        r = {}
        for v in WEATHER_VARS:
            e = g[f"{v}_fc24"] - g[f"{v}_an_t"]
            r[f"{v}_bias"] = e.mean()
            r[f"{v}_mae"] = e.abs().mean()
            r[f"{v}_corr"] = g[f"{v}_fc24"].corr(g[f"{v}_an_t"])
        r["rain_flag_agree_%"] = 100 * (g["is_rain_fc24"] == g["is_rain_an_t"]).mean()
        r["snow_flag_agree_%"] = 100 * (g["is_snow_fc24"] == g["is_snow_an_t"]).mean()
        return pd.Series(r)

    with np.errstate(invalid="ignore", divide="ignore"):       # a month without any precipitation has no correlation
        by_year = d.groupby("year").apply(stats)
        by_month = d.groupby(["year", "month"]).apply(stats)
    return by_year.round(3), by_month.round(3)


def plot_skill(by_month):
    """Forecast minus observed, by month: if the bias moved between years, a model trained on 2024 forecasts
    reads 2025 forecasts differently."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, v, unit in ((axes[0], "temperature_2m", "°C"), (axes[1], "wind_speed_10m", "km/h")):
        for y, color in ((2024, sc.GRAY), (2025, sc.BLUE)):
            if y in by_month.index.get_level_values(0):
                s = by_month.loc[y, f"{v}_bias"]
                ax.plot(s.index.astype(int), s.values, marker="o", markersize=6, color=color, label=str(y))
        ax.axhline(0, color=sc.INK, lw=0.8)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("month")
        ax.set_ylabel(f"forecast minus observed ({unit})")
        ax.set_title(f"{v.replace('_', ' ')}: mean forecast error by month")
        ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def novelty(df, t, var="temperature_2m_fc24"):
    """Where each 2025 value falls in the 2024 values of the same calendar month (percentile, all zones):
    losses piling up at the tails would point to extrapolation; losses spread evenly would not."""
    ref = df[(df["year"] == 2024) & df[var].notna()]
    pct = pd.Series(np.nan, index=t.index)
    for m, g in t[t[var].notna()].groupby("month"):
        r = np.sort(ref.loc[ref["month"] == m, var].values)
        if len(r):
            p = np.minimum(100 * np.searchsorted(r, g[var].values, side="right") / len(r), 99.999)
            p[g[var].values < r[0]] = -1
            p[g[var].values > r[-1]] = 101
            pct.loc[g.index] = p
    labels = [b[2] for b in NOVELTY_BANDS]
    band = pd.cut(pct, [b[0] for b in NOVELTY_BANDS] + [np.inf], labels=labels, right=False)
    return decompose(t.assign(band=band), "band").reindex(labels)


# --- 3. is the gap real? -------------------------------------------------------------------------------
def bootstrap(t, a="fc24", b="none", n=2000, seed=0):
    """Resample whole days of 2025 (keeps the dependence within a day) and recompute the MAE difference a - b."""
    day = t["bin_start"].dt.normalize()
    g = pd.DataFrame({"d": t[f"ae_{a}"] - t[f"ae_{b}"], "base": t[f"ae_{b}"]}).groupby(day.values)
    s = g.agg(d=("d", "sum"), base=("base", "sum"), n=("d", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    d, base, cnt = s["d"].values[idx].sum(1), s["base"].values[idx].sum(1), s["n"].values[idx].sum(1)
    diff, pct = d / cnt, 100 * d / base
    return {"compare": f"{a} - {b}", "days": len(s), "mae_diff": float(s["d"].sum() / s["n"].sum()),
            "mae_diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "pct": float(100 * s["d"].sum() / s["base"].sum()),
            "pct_ci95": [float(np.percentile(pct, 2.5)), float(np.percentile(pct, 97.5))],
            "share_of_resamples_above_0": float((diff > 0).mean()), "draws": n,
            "_draws_pct": pct}


def plot_bootstrap(results):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = {"fc24 - none": sc.BLUE, "an_t - none": sc.ORANGE, "fc24 - an_t": sc.VIOLET}
    for r in results:
        ax.hist(r["_draws_pct"], bins=60, alpha=0.55, color=colors.get(r["compare"], sc.GRAY),
                label=f"{r['compare']}: {r['pct']:+.2f}% (95% CI {r['pct_ci95'][0]:+.2f} to {r['pct_ci95'][1]:+.2f})")
    ax.axvline(0, color=sc.INK, lw=1)
    ax.set_xlabel("% difference in 2025 MAE (resampling whole days)")
    ax.set_ylabel("resamples")
    ax.set_title("Is the weather gap larger than day-to-day chance?")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout()
    return fig


# --- 4. how the forecast model reacts to temperature and wind -------------------------------------------
def response_curve(df, var, trial=False, kind=None, n=4000, points=25, seed=0):
    """Partial dependence: set `var` to each grid value on a random sample of 2025 rows (forecast present),
    keep every other input, and average the fc24 model's prediction. Shown as % against the sample's own
    predictions. is_snow_fc24 follows temperature (precipitation > 0 and temperature <= 1 C)."""
    kind = kind or sc.main_kind(trial)
    m, info = sc.load_model(H, f"{kind}_fc24", trial)
    pool = df[(df["fold"] == TEST_FOLD) & df[var].notna()]
    s = pool.sample(min(n, len(pool)), random_state=seed)
    X = train._X(s, info["features"], kind)
    base = m.predict(X).mean()
    lo, hi = np.nanpercentile(df[var], [0.5, 99.5])
    grid = np.linspace(lo, hi, points)
    out = []
    for v in grid:
        Xv = X.copy()
        Xv[var] = np.float32(v)
        if var == "temperature_2m_fc24":
            Xv["is_snow_fc24"] = ((Xv["precipitation_fc24"] > 0) & (Xv[var] <= 1.0)).astype("float32").where(
                Xv["precipitation_fc24"].notna())
        out.append(100 * (m.predict(Xv).mean() / base - 1))
    return pd.DataFrame({var: grid, "prediction_change_%": out})


def plot_response(curves, df):
    fig, axes = plt.subplots(2, len(curves), figsize=(6 * len(curves), 6), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]})
    axes = np.atleast_2d(axes).reshape(2, len(curves))
    for j, (var, c) in enumerate(curves.items()):
        ax = axes[0, j]
        ax.plot(c[var], c["prediction_change_%"], color=sc.BLUE, marker="o", markersize=4)
        ax.axhline(0, color=sc.INK, lw=0.8)
        ax.set_ylabel("mean prediction change (%)")
        ax.set_title(f"Forecast model's response to {var}")
        ax = axes[1, j]
        bins = np.linspace(c[var].min(), c[var].max(), 40)
        for y, color in ((2024, sc.GRAY), (2025, sc.BLUE)):
            vals = df.loc[df["year"] == y, var].dropna()
            ax.hist(vals, bins=bins, color=color, alpha=0.55, density=True, label=str(y))
        ax.set_xlabel(var)
        ax.set_ylabel("share of rows")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def write_summary(obj, trial=False, path=None):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    p = path or os.path.join(out_dir(trial), "summary.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=1, ensure_ascii=False)
    return p


# --- step 1 (11b): precipitation-only forecast weather -----------------------------------------------------
PRECIP_COLS = ["precipitation_fc24", "is_rain_fc24", "precip_fc24_6h"]
VARIANT = "fc24p"           # forecast weather, precipitation columns only
KIND = "hgb2"


def precip_columns():
    """The h = 96 columns with only the precipitation part of the forecast weather: temperature, wind and
    is_snow (which is derived from temperature) are left out; everything else as in feature_columns(96)."""
    return feature_columns(H, "none") + PRECIP_COLS


def run_dir(trial=False):
    d = os.path.join(DRIVE_ROOT, "weather_followup", *(["_trial"] if trial else []), "precip_only")
    os.makedirs(d, exist_ok=True)
    return d


def _path(name, trial):
    return os.path.join(run_dir(trial), name)


def _save_metrics(rows, name, trial):
    """Merge rows into precip_only/<name>.csv (same columns as metrics/*.csv), replacing rows with the same key."""
    p = _path(f"{name}.csv", trial)
    new = pd.DataFrame(rows)[ev.METRIC_COLS]
    if os.path.exists(p):
        old = pd.read_csv(p, dtype={"group_value": str})
        keys = set(map(tuple, new[ev.KEY].astype(str).values))
        old = old[[tuple(k) not in keys for k in old[ev.KEY].astype(str).values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)


def load_variant_metrics(name, trial=False):
    p = _path(f"{name}.csv", trial)
    return pd.read_csv(p, dtype={"group_value": str}) if os.path.exists(p) else pd.DataFrame(columns=ev.METRIC_COLS)


def reference(trial=False):
    """What the variant has to beat: the locked round-2 HGB with the full forecast weather. A TRIAL run falls
    back to the round-1 TRIAL lock when 07b was never run in TRIAL mode (it only checks that the steps run)."""
    locks = train.load_locks(trial)
    ref = locks.get(f"{KIND}_h{H}") or (locks.get(f"hgb_h{H}") if trial else None)
    if ref is None:
        raise RuntimeError(f"no {KIND}_h{H} lock in models/locked_config.json: run 07b first")
    return ref


def run_cv_precip(df, trial=False, log=print):
    """Fit the locked hgb2 settings with precip_columns() on each 2024 fold not yet in precip_only/cv_runs.csv."""
    ref = reference(trial)
    kind = ref["model"]
    cols = precip_columns()
    path = _path("cv_runs.csv", trial)
    for k in range(4):
        done = train._runs(path)
        if not done.empty and (done["fold"] == k).any():
            log(f"  skip fold{k} (done)")
            continue
        tr = df["fold"].between(0, 3) & (df["fold"] != k)
        va = df["fold"] == k
        m, sec = train._fit(kind, ref["params"], train._X(df[tr], cols, kind), df.loc[tr, "y"])
        pred = m.predict(train._X(df[va], cols, kind))
        rows = ev.metric_rows(df[va], pred, kind, H, VARIANT, f"fold{k}")
        _save_metrics(rows, "validation", trial)
        train._log(path, {"model": kind, "config": ref["config"], "horizon": H, "weather_source": VARIANT, "fold": k,
                          "mae": rows[0]["mae"], "rmse": rows[0]["rmse"], "n_train": int(tr.sum()), "n_val": int(va.sum()),
                          "seconds": round(sec, 1), "n_iter": int(m.n_iter_),
                          "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        log(f"  fold{k}: MAE {rows[0]['mae']:.4f} RMSE {rows[0]['rmse']:.4f} ({sec:.0f}s, {m.n_iter_} iters)")
    r = train._runs(path)
    if r["fold"].nunique() == 4:
        _save_metrics(ev.cv_mean_rows(load_variant_metrics("validation", trial).to_dict("records")), "validation", trial)
    return r


def decide(trial=False):
    """Apply the rule written in 11a, once: adopted only if the 4-fold mean MAE is below the reference's.
    Written to precip_only/decision.json before 2025 is scored; never rewritten."""
    p = _path("decision.json", trial)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    r = train._runs(_path("cv_runs.csv", trial))
    if r.empty or r["fold"].nunique() < 4:
        raise RuntimeError("run all 4 folds first (run_cv_precip)")
    ref = reference(trial)
    main = train._runs(train.cv_log_path(trial))
    main = main[(main.model == ref["model"]) & (main.horizon == H) & (main.weather_source == ref["weather_source"])
                & (main.config == ref["config"])].sort_values("fold")
    r = r.sort_values("fold")
    dec = {"variant": VARIANT, "weather_columns": PRECIP_COLS, "config": ref["config"], "settings": ref["params"],
           "variant_validation_mae": round(float(r["mae"].mean()), 4),
           "reference_validation_mae": ref["validation_mae"],
           "variant_folds": [round(float(x), 4) for x in r["mae"]],
           "reference_folds": [round(float(x), 4) for x in main["mae"]],
           "variant_iters": [int(x) for x in r["n_iter"]],
           "rule": "adopted only if the 2024 4-fold mean MAE is below the locked hgb2 (full forecast weather) value; "
                   "written before 2025 is scored; 2025 is scored once and reported either way",
           "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    dec["adopted"] = bool(dec["variant_validation_mae"] < dec["reference_validation_mae"])
    with open(p, "w", encoding="utf-8") as f:
        json.dump(dec, f, indent=1)
    return dec


def final_test(df, trial=False, log=print):
    """Refit on all of 2024 and score 2025 once (only after decision.json exists); save model, params, predictions."""
    if not os.path.exists(_path("decision.json", trial)):
        raise RuntimeError("decide() first: the adoption decision is written before 2025 is scored")
    if os.path.exists(_path("final_runs.csv", trial)):
        log("  skip (2025 already scored once)")
        return None
    ref = reference(trial)
    kind = ref["model"]
    cols = precip_columns()
    tr, te = df["fold"].between(0, 3), df["fold"] == TEST_FOLD
    m, sec = train._fit(kind, ref["params"], train._X(df[tr], cols, kind), df.loc[tr, "y"])
    pred = m.predict(train._X(df[te], cols, kind))
    rows = ev.metric_rows(df[te], pred, kind, H, VARIANT, "test")
    _save_metrics(rows, "test", trial)
    d = df.loc[te]
    pd.DataFrame({"zone_id": d["zone_id"].astype(int).values, "bin_start": d["bin_start"].values, "_k": d["_k"].values,
                  "y_true": d["y"].astype("float32").values, "y_pred": np.asarray(pred, dtype="float32")}
                 ).to_parquet(_path("predictions_2025.parquet", trial), index=False)
    md = _path("model", trial)
    os.makedirs(md, exist_ok=True)
    joblib.dump(m, os.path.join(md, "model.joblib"), compress=3)
    info = {"model": kind, "horizon": H, "weather_source": VARIANT, "config": ref["config"], "params": ref["params"],
            "fixed": train._fixed(kind), "features": cols, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "seconds_fit": round(sec, 1), "n_iter": int(m.n_iter_), "sklearn": sklearn.__version__,
            "runtime": describe_runtime(), "test_mae": rows[0]["mae"], "test_rmse": rows[0]["rmse"]}
    with open(os.path.join(md, "params.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    train._log(_path("final_runs.csv", trial), {"name": f"{kind}_{VARIANT}", "mae": info["test_mae"], "rmse": info["test_rmse"],
                                                "seconds": info["seconds_fit"], "n_iter": info["n_iter"],
                                                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log(f"  2025 MAE {info['test_mae']:.4f} RMSE {info['test_rmse']:.4f} (fit {sec:.0f}s, {m.n_iter_} iters)")
    return info


ALL_VERSIONS = ("none", "fc24", "fc24p", "an_t")
VERSION_LABELS = {"none": "no weather", "fc24": "forecast, all columns", "fc24p": "forecast, precipitation only",
                  "an_t": "observed (upper bound)"}
VERSION_COLORS = {"none": sc.GRAY, "fc24": sc.BLUE, "fc24p": sc.AQUA, "an_t": sc.ORANGE}


def variant_frame(df, trial=False):
    """2025 rows with the three original weather versions and the precipitation-only one (ae_fc24p, d_fc24p)."""
    t = test_frame(df, trial, reference(trial)["model"])
    p = pd.read_parquet(_path("predictions_2025.parquet", trial)).rename(columns={"zone_id": "_z", "y_pred": "y_pred_fc24p"})
    p["bin_start"] = sc._naive(p["bin_start"])
    t = t.assign(_z=t["zone_id"].astype(int)).merge(p[["_z", "bin_start", "_k", "y_pred_fc24p"]],
                                                    on=["_z", "bin_start", "_k"], how="left").drop(columns="_z")
    t["ae_fc24p"] = (t["y_pred_fc24p"] - t["y"]).abs()
    t["d_fc24p"] = t["ae_fc24p"] - t["ae_none"]
    return t


def compare(t, by=None):
    """MAE of the four versions (whole year or per group) and each one's change against no weather."""
    g = t.groupby(by, observed=True) if by else t.assign(_all="2025").groupby("_all")
    out = pd.DataFrame({"rows": g.size()})
    for w in ALL_VERSIONS:
        out[f"mae_{w}"] = g[f"ae_{w}"].mean()
    for w in ("fc24", "fc24p", "an_t"):
        out[f"{w}_vs_none_%"] = 100 * (out[f"mae_{w}"] / out["mae_none"] - 1)
    if out.index.dtype.kind == "f" and (out.index == out.index.round()).all():
        out.index = out.index.astype(int)
    return out


def cv_compare(trial=False):
    """2024 fold-mean MAE of the original versions and the variant: all rows, rows with a forecast, by observed
    weather. A group missing from a fold (e.g. no snow that week) is averaged over the folds that have it."""
    v = ev.load_metrics("validation", trial)
    v = v[(v.model == reference(trial)["model"]) & (v.horizon == H)]
    m = pd.concat([v, load_variant_metrics("validation", trial)])
    m = m[m.split.str.startswith("fold")]
    label = {("all", "all"): "all rows", ("fc24_available", "1"): "rows with a forecast",
             ("weather", "dry"): "observed dry", ("weather", "rain"): "observed rain", ("weather", "snow"): "observed snow"}
    m = m[[k in label for k in zip(m.group_type, m.group_value)]]
    m = m.assign(rows=[label[k] for k in zip(m.group_type, m.group_value)])
    out = m.pivot_table(index="rows", columns="weather_source", values="mae")
    return out[[c for c in ALL_VERSIONS if c in out.columns]].reindex(list(label.values())).round(4)


def plot_variant(by_cond, by_month):
    """MAE change against no weather, by observed weather (left) and by month (right), for the three weather versions."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 2]})
    vs = ("fc24", "fc24p", "an_t")
    for ax, tab, xl in ((axes[0], by_cond, "observed weather in the target hour"), (axes[1], by_month, "month (2025)")):
        x = np.arange(len(tab))
        w = 0.8 / len(vs)
        for j, v in enumerate(vs):
            ax.bar(x + (j - 1) * w, tab[f"{v}_vs_none_%"], w * 0.92, color=VERSION_COLORS[v], label=VERSION_LABELS[v])
        ax.set_xticks(x, [str(i) for i in tab.index])
        ax.axhline(0, color=sc.INK, lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel("% change in 2025 MAE vs no weather")
    axes[0].set_title("By observed weather")
    axes[1].set_title("By month")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.tight_layout()
    return fig
