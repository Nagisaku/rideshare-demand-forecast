"""Deployment under data latency (notebook 13_latency_deploy.ipynb, outputs under latency/).

TLC publishes trip records about two months after the month ends, so at any real forecast time the last
two months of pickup counts do not exist and every lag feature of the day-ahead model (yesterday, the last
7 days, the same slot in the last 4 weeks) is missing. This module measures what that costs on 2025 and
fits one model that needs no lags. Nothing earlier is retrained or rewritten; everything is written to
latency/ (TRIAL: latency/_trial/).

Release rule used for 2025: a target day in month m is forecast with counts known up to the last day of
month m-2 (the data month published at the start of month m). gap_days = target date - last known date,
29..62 days over the year.

Methods on the same 2025 rows at h = 96 (one model name each in latency/test.csv):
  hgb2           the main model with true lags (reference; impossible to run live)
  four_week_avg  the baseline with true lags (reference)
  recursive      the main model run day by day from the last known date, its own predictions fed back as lags
  proxy_lags     the main model with lags taken from the weekday-aligned slots 364 days earlier, scaled by
                 g = last 28 known days / the same 28 days a year earlier (g = 1 when that earlier window
                 starts before 2024-01-01, i.e. for January and February targets)
  hgb_nolag      HGB (locked round-2 settings) on zone + calendar + precipitation forecast only; 4-fold CV on
                 2024, refit on 2024, scored once on 2025; saved to latency/model/ for the dashboard
  seasonal_52w   g x the count 364 days earlier (no model)
  profile_2024   2024 mean count by zone x day of week x slot (no model)
Extra group_type "gap_days": MAE by days since the last known count. For recursive this group also uses the
warm-up days of each monthly run (month m-1 at gaps 1..31), so its curve covers 1..62 days.

Lag features are rebuilt here in numpy from the wall-clock grid (96 slots per day, DST as flags) with the same
definitions as features.build_features; check_reconstruction() proves it by recomputing the 2025 lags from the
true counts and comparing them, and the resulting predictions, with the stored ones.
"""
import json
import os
import time
import warnings
from datetime import date, datetime, timedelta, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from . import evaluate as ev
from . import showcase as sc
from . import train
from .config import BK_ZONES, DRIVE_ROOT
from .features import LAG_GAP, TEST_FOLD, feature_columns
from .manifest import describe_runtime
from .weather_followup import PRECIP_COLS

H = 96
WEATHER = "fc24p"
NOLAG = "hgb_nolag"
GRID_START = date(2024, 1, 1)
N_DAYS = 731
SLOTS = 96
YEAR_SLOTS = 364 * SLOTS
LAG_COLS = [c for c, g in LAG_GAP.items() if g >= H]
MODEL_METHODS = ["hgb2", "recursive", "proxy_lags", NOLAG]            # weather_source fc24p
PLAIN_METHODS = ["four_week_avg", "seasonal_52w", "profile_2024"]      # weather_source none
METHODS = ["hgb2", "four_week_avg", "recursive", "proxy_lags", NOLAG, "seasonal_52w", "profile_2024"]
DEPLOYABLE = {"hgb2": False, "four_week_avg": False, "recursive": True, "proxy_lags": True, NOLAG: True,
              "seasonal_52w": True, "profile_2024": True}
LABELS = {"hgb2": "main model, true lags (not deployable)", "four_week_avg": "four-week average, true lags (not deployable)",
          "recursive": "main model, recursive", "proxy_lags": "main model, lags from 52 weeks earlier",
          NOLAG: "HGB, calendar + precipitation forecast, no lags", "seasonal_52w": "same slot 52 weeks earlier x growth",
          "profile_2024": "2024 profile (zone x weekday x slot)"}
COLORS = {"hgb2": "#1f1f1f", "four_week_avg": "#7a7a7a", "recursive": "#4c9ed9", "proxy_lags": "#2ca02c",
          NOLAG: "#f2c200", "seasonal_52w": "#b5b5ad", "profile_2024": "#d9d9d2"}


# --- paths ---------------------------------------------------------------------------------------
def run_dir(trial=False):
    d = os.path.join(DRIVE_ROOT, "latency", *(["_trial"] if trial else []))
    os.makedirs(d, exist_ok=True)
    return d


def _path(name, trial):
    return os.path.join(run_dir(trial), name)


def model_dir(trial=False):
    d = _path("model", trial)
    os.makedirs(d, exist_ok=True)
    return d


def _rel(p):
    return os.path.relpath(p, DRIVE_ROOT).replace(os.sep, "/")


def nolag_columns():
    """zone + calendar + the three precipitation forecast columns of the main model; no lag column."""
    return [c for c in feature_columns(H, "none") if c not in LAG_GAP] + PRECIP_COLS


# --- metrics files (same schema as metrics/*.csv) ---------------------------------------------------
def _save_metrics(rows, name, trial):
    p = _path(f"{name}.csv", trial)
    new = pd.DataFrame(rows)[ev.METRIC_COLS]
    if os.path.exists(p):
        old = pd.read_csv(p, dtype={"group_value": str})
        keys = set(map(tuple, new[ev.KEY].astype(str).values))
        old = old[[tuple(k) not in keys for k in old[ev.KEY].astype(str).values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    return p


def load_metrics(name, trial=False):
    p = _path(f"{name}.csv", trial)
    return pd.read_csv(p, dtype={"group_value": str}) if os.path.exists(p) else pd.DataFrame(columns=ev.METRIC_COLS)


# --- the main model and its stored 2025 predictions ---------------------------------------------------
def main_model(trial=False):
    """(fitted model, params.json, main_model.json entry for h96, main_model.json) from models/main_model.json."""
    from . import precip_main
    with open(precip_main.main_model_path(trial), encoding="utf-8") as f:
        doc = json.load(f)
    h = doc["horizons"]["h96"]
    d = os.path.join(DRIVE_ROOT, h["model_dir"])
    with open(os.path.join(d, "params.json"), encoding="utf-8") as f:
        info = json.load(f)
    return joblib.load(os.path.join(d, "model.joblib")), info, h, doc


def reference(trial=False):
    """Settings for the lag-free model: the locked round-2 HGB. A TRIAL run falls back to the round-1 TRIAL lock."""
    locks = train.load_locks(trial)
    ref = locks.get(f"hgb2_h{H}") or (locks.get(f"hgb_h{H}") if trial else None)
    if ref is None:
        raise RuntimeError(f"no hgb2_h{H} lock in models/locked_config.json: run 07b first")
    return ref


# --- data ----------------------------------------------------------------------------------------
def load_rows(zones=None):
    """Both years of the feature table, including 2024 week 0 (its counts feed the 52-week proxy for early
    January 2025): calendar, the h = 96 lag columns, the precipitation forecast, and the evaluation groups.
    n = slot index on the wall-clock grid from 2024-01-01 (96 per day); rows sorted by (n, zone_id)."""
    cols = list(dict.fromkeys(ev.EVAL_COLS + feature_columns(H, "none") + PRECIP_COLS))
    filters = [("zone_id", "in", list(zones))] if zones else None
    df = pd.read_parquet(os.path.join(DRIVE_ROOT, "features", "zone_15min"), columns=cols, filters=filters)
    for c in df.columns:
        if c in ("zone_id", "special_day", "day_type", "bin_start", "fold", "y"):
            continue
        if df[c].dtype.kind in "fiu":
            df[c] = df[c].astype("float32")
    df["zone_id"] = pd.Categorical(df["zone_id"].astype(int), categories=BK_ZONES)
    df["special_day"] = pd.Categorical(df["special_day"], categories=ev.SPECIAL_DAYS)
    df["y"] = df["y"].astype("float64")
    df = ev.add_groups(df)
    df["bin_start"] = sc._naive(df["bin_start"])
    df["n"] = ((df["bin_start"].dt.normalize() - pd.Timestamp(GRID_START)).dt.days * SLOTS
               + df["slot_of_day"].astype(int)).astype("int64")
    df["_k"] = df.groupby(["zone_id", "bin_start"], observed=True).cumcount()
    df = df.sort_values(["n", "zone_id"]).reset_index(drop=True)
    return df


def grid(df):
    """(zone list, zone index per row, Y[zone, n] true counts on the full grid, NaN where the table has no row)."""
    zs = sorted(df["zone_id"].astype(int).unique())
    zmap = {z: i for i, z in enumerate(zs)}
    zi = df["zone_id"].astype(int).map(zmap).to_numpy()
    n = df["n"].to_numpy()
    Y = np.full((len(zs), N_DAYS * SLOTS), np.nan)
    Y[zi, n] = df["y"].to_numpy()
    return zs, zi, Y


def check_grid(df, zs):
    """Every zone has one row per grid slot it covers; the grid itself is 96 per day (DST only as flags)."""
    per_zone = df.groupby("zone_id", observed=True)["n"].agg(["size", "nunique"])
    return {"zones": len(zs), "rows": int(len(df)), "rows_per_zone_unique_n": bool((per_zone["size"] == per_zone["nunique"]).all()),
            "n_min": int(df["n"].min()), "n_max": int(df["n"].max()), "grid_slots": N_DAYS * SLOTS,
            "full_grid": bool(len(df) == len(zs) * N_DAYS * SLOTS)}


# --- lag features on a series grid -------------------------------------------------------------------
def lag_features(S, zi, n):
    """The nine h = 96 lag columns for targets (zi, n) read from the series grid S[zone, slot]; NaN where the
    history is missing, with the same partial-window rules as features.build_features."""
    Z, N = S.shape
    out = {}

    def at(k):
        m = n - k
        ok = m >= 0
        v = np.full(len(n), np.nan)
        v[ok] = S[zi[ok], m[ok]]
        return v

    out["lag_96"], out["lag_192"] = at(96), at(192)
    out["mean_d1_7"] = np.mean(np.stack([at(96 * k) for k in range(1, 8)]), axis=0)      # NaN if any day missing
    valid = ~np.isnan(S)
    C = np.zeros((Z, N + 1))
    C[:, 1:] = np.cumsum(np.where(valid, S, 0.0), axis=1)
    V = np.zeros((Z, N + 1), dtype=np.int64)
    V[:, 1:] = np.cumsum(valid, axis=1)

    def window(lo, hi):                 # sum of S[n-hi .. n-lo] when every value exists
        a, b = n - hi, n - lo + 1
        ok = a >= 0
        s = np.full(len(n), np.nan)
        za, aa, bb = zi[ok], a[ok], b[ok]
        vals = C[za, bb] - C[za, aa]
        vals[(V[za, bb] - V[za, aa]) != (hi - lo + 1)] = np.nan
        s[ok] = vals
        return s

    out["sum_l96_191"] = window(96, 191)
    out["mean_l96_100"] = window(96, 100) / 5.0
    w = np.stack([at(672 * k) for k in range(1, 5)])
    avail = (~np.isnan(w)).sum(axis=0)
    out["lag_672"] = w[0]
    out["weeks_available"] = avail.astype("float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["mean_w1_4"] = np.where(avail > 0, np.nanmean(w, axis=0), np.nan)
        out["std_w1_4"] = np.where(avail > 1, np.nanstd(w, axis=0, ddof=1), np.nan)
    return out


def _with_lags(frame, feats, scale=None):
    """frame copy with the lag columns replaced by feats (float32 like the training table); scale multiplies
    every lag column except weeks_available (used by the proxy: lags are linear in the series)."""
    f = frame.copy()
    for c in LAG_COLS:
        v = feats[c]
        if scale is not None and c != "weeks_available":
            v = v * scale
        f[c] = v.astype("float32")
    return f


def _predict(model, info, frame):
    return np.asarray(model.predict(train._X(frame, info["features"], info["model"])), dtype="float64")


def check_reconstruction(df, zi, Y, model, info, doc):
    """Gap 0: lags rebuilt from the true counts must equal the stored 2025 lag columns, and the main model on
    them must reproduce its stored 2025 predictions."""
    m25 = (df["fold"] == TEST_FOLD).to_numpy()
    feats = lag_features(Y, zi[m25], df["n"].to_numpy()[m25])
    diffs = {c: float(np.nanmax(np.abs(feats[c].astype("float32") - df.loc[m25, c].to_numpy()))) for c in LAG_COLS}
    nans = {c: int(np.isnan(feats[c]).sum()) for c in LAG_COLS}
    frame = _with_lags(df.loc[m25], feats)
    pred = _predict(model, info, frame)
    stored = _stored_main(df.loc[m25], doc)
    ok = ~np.isnan(stored)
    return {"max_abs_feature_diff": diffs, "rebuilt_nan_count": nans,
            "max_abs_prediction_diff": float(np.max(np.abs(pred[ok] - stored[ok]))),
            "rows_compared": int(ok.sum()), "rows_2025": int(m25.sum()),
            "mae_rebuilt": float(np.mean(np.abs(pred - df.loc[m25, "y"].to_numpy()))),
            "mae_stored": float(np.mean(np.abs(stored[ok] - df.loc[m25, "y"].to_numpy()[ok])))}


def _stored_main(frame, doc):
    """The main model's stored 2025 predictions (the file and column named in models/main_model.json), aligned to frame."""
    col = doc["horizons"]["h96"]["prediction_column"]
    p = pd.read_parquet(os.path.join(DRIVE_ROOT, doc["predictions"]), columns=["zone_id", "bin_start", col], filters=[("horizon", "=", H)])
    p["bin_start"] = sc._naive(p["bin_start"])
    p["_k"] = p.groupby(["zone_id", "bin_start"]).cumcount()
    return sc._join(frame[["zone_id", "bin_start", "_k"]], p, [col])[col].to_numpy(dtype="float64")


# --- the release calendar ------------------------------------------------------------------------------
def month_cutoff(m):
    """Last known date for targets in month m of 2025: the last day of month m-2."""
    y, mm = (2025, m - 2) if m > 2 else (2024, m + 10)
    first_next = date(y + (mm == 12), mm % 12 + 1, 1)
    return first_next - timedelta(days=1)


def day_index(d):
    return (d - GRID_START).days


def growth_factors(Y):
    """g per 2025 month: sum of the last 28 known days / sum of the same 28 days 364 days earlier (all zones);
    1.0 when the earlier window starts before the grid."""
    out = {}
    for m in range(1, 13):
        cut = month_cutoff(m)
        lo, hi = day_index(cut) - 27, day_index(cut) + 1
        if lo - 364 < 0:
            out[m] = 1.0
            continue
        now = np.nansum(Y[:, lo * SLOTS:hi * SLOTS])
        before = np.nansum(Y[:, (lo - 364) * SLOTS:(hi - 364) * SLOTS])
        out[m] = float(now / before) if before > 0 else 1.0
    return out


def release_table():
    rows = []
    for m in range(1, 13):
        cut = month_cutoff(m)
        first, last = date(2025, m, 1), date(2025 + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
        rows.append({"target_month": m, "last_known_date": str(cut), "gap_first_day": (first - cut).days, "gap_last_day": (last - cut).days})
    return pd.DataFrame(rows).set_index("target_month")


# --- methods -----------------------------------------------------------------------------------------
def _day_slices(df):
    n = df["n"].to_numpy()
    starts = np.searchsorted(n, np.arange(N_DAYS) * SLOTS)
    ends = np.searchsorted(n, np.arange(1, N_DAYS + 1) * SLOTS)
    return starts, ends


def recursive_predict(df, zi, Y, model, info, log=print):
    """Month by month: wipe the grid after the last known date, then predict each day with lags read from the
    grid (true counts up to the cutoff, own predictions after) and write the predictions back.
    Returns (pred, gap) aligned with df for the target months, and the warm-up rows (index, pred, gap)."""
    n = df["n"].to_numpy()
    starts, ends = _day_slices(df)
    pred, gap = np.full(len(df), np.nan), np.zeros(len(df), dtype="int64")
    warm_idx, warm_pred, warm_gap = [], [], []
    t0 = time.time()
    for m in range(1, 13):
        cut = month_cutoff(m)
        S = Y.copy()
        S[:, (day_index(cut) + 1) * SLOTS:] = np.nan
        d, last = cut + timedelta(days=1), date(2025 + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
        steps = 0
        while d <= last:
            di = day_index(d)
            a, b = starts[di], ends[di]
            if b > a:
                idx = np.arange(a, b)
                feats = lag_features(S, zi[idx], n[idx])
                p = _predict(model, info, _with_lags(df.iloc[idx], feats))
                S[zi[idx], n[idx]] = p
                g = (d - cut).days
                if d.year == 2025 and d.month == m:
                    pred[idx], gap[idx] = p, g
                else:
                    warm_idx.append(idx), warm_pred.append(p), warm_gap.append(np.full(len(idx), g))
                steps += 1
            d += timedelta(days=1)
        log(f"  month {m:2d}: known to {cut}, {steps} day steps, {time.time() - t0:.0f}s so far")
    warm = (np.concatenate(warm_idx), np.concatenate(warm_pred), np.concatenate(warm_gap)) if warm_idx else None
    return pred, gap, warm


def proxy_predict(df, zi, Y, model, info, m25):
    """Main model on 2025 rows with lags read from the series shifted back 364 days and scaled by the month's g.
    Also returns the seasonal_52w baseline (g x the value 364 days earlier) and the g table."""
    P = np.full_like(Y, np.nan)
    P[:, YEAR_SLOTS:] = Y[:, :-YEAR_SLOTS]
    idx = np.flatnonzero(m25)
    n = df["n"].to_numpy()[idx]
    feats = lag_features(P, zi[idx], n)
    g = growth_factors(Y)
    month = df["bin_start"].dt.month.to_numpy()[idx]
    scale = np.array([g[int(k)] for k in month])
    pred = np.full(len(df), np.nan)
    pred[idx] = _predict(model, info, _with_lags(df.iloc[idx], feats, scale))
    seasonal = np.full(len(df), np.nan)
    seasonal[idx] = scale * P[zi[idx], n]
    return pred, seasonal, g


def profile_predict(df, m25):
    """2024 mean count by zone x day of week x slot, applied to 2025 rows."""
    d24 = df[df["bin_start"].dt.year == 2024]
    prof = d24.groupby([d24["zone_id"].astype(int), d24["dow"].astype(int), d24["slot_of_day"].astype(int)], observed=True)["y"].mean()
    t = df.loc[m25]
    key = pd.MultiIndex.from_arrays([t["zone_id"].astype(int), t["dow"].astype(int), t["slot_of_day"].astype(int)])
    pred = np.full(len(df), np.nan)
    pred[np.flatnonzero(m25)] = prof.reindex(key).to_numpy()
    return pred


# --- the lag-free model ------------------------------------------------------------------------------------
def run_cv_nolag(df, trial=False, log=print):
    """Locked round-2 settings on zone + calendar + precipitation forecast, each 2024 fold not yet in latency/cv_runs.csv."""
    ref = reference(trial)
    kind, cols = ref["model"], nolag_columns()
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
        rows = ev.metric_rows(df[va], pred, NOLAG, H, WEATHER, f"fold{k}")
        _save_metrics(rows, "validation", trial)
        train._log(path, {"model": NOLAG, "config": ref["config"], "horizon": H, "weather_source": WEATHER, "fold": k,
                          "mae": rows[0]["mae"], "rmse": rows[0]["rmse"], "n_train": int(tr.sum()), "n_val": int(va.sum()),
                          "seconds": round(sec, 1), "n_iter": int(m.n_iter_),
                          "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        log(f"  fold{k}: MAE {rows[0]['mae']:.4f} RMSE {rows[0]['rmse']:.4f} ({sec:.0f}s, {m.n_iter_} iters)")
    r = train._runs(path)
    if not r.empty and r["fold"].nunique() == 4:
        _save_metrics(ev.cv_mean_rows(load_metrics("validation", trial).to_dict("records")), "validation", trial)
    return r


def final_nolag(df, trial=False, log=print):
    """Refit on all of 2024, score 2025 once, save latency/model/ (model.joblib + params.json) and the 2025
    predictions; a second call loads the saved predictions instead of fitting again."""
    pp = _path("predictions_nolag_2025.parquet", trial)
    if os.path.exists(_path("final_runs.csv", trial)) and os.path.exists(pp):
        log("  skip (2025 already scored once); loading saved predictions")
        return pd.read_parquet(pp)
    ref = reference(trial)
    kind, cols = ref["model"], nolag_columns()
    tr, te = df["fold"].between(0, 3), df["fold"] == TEST_FOLD
    m, sec = train._fit(kind, ref["params"], train._X(df[tr], cols, kind), df.loc[tr, "y"])
    pred = m.predict(train._X(df[te], cols, kind))
    rows = ev.metric_rows(df[te], pred, NOLAG, H, WEATHER, "test")
    _save_metrics(rows, "test", trial)
    d = df.loc[te]
    out = pd.DataFrame({"zone_id": d["zone_id"].astype(int).values, "bin_start": d["bin_start"].values, "_k": d["_k"].values,
                        "y_true": d["y"].astype("float32").values, "y_pred": np.asarray(pred, dtype="float32")})
    out.to_parquet(pp, index=False)
    md = model_dir(trial)
    joblib.dump(m, os.path.join(md, "model.joblib"), compress=3)
    info = {"model": NOLAG, "kind": kind, "horizon": H, "weather_source": WEATHER, "config": ref["config"], "params": ref["params"],
            "fixed": train._fixed(kind), "features": cols, "categorical": {"zone_id": BK_ZONES, "special_day": ev.SPECIAL_DAYS},
            "n_train": int(tr.sum()), "n_test": int(te.sum()), "train_rows": "2024 folds 0-3 (2024-01-08 .. 2024-12-31)",
            "seconds_fit": round(sec, 1), "n_iter": int(m.n_iter_), "sklearn": sklearn.__version__, "runtime": describe_runtime(),
            "test_mae": rows[0]["mae"], "test_rmse": rows[0]["rmse"],
            "note": "no lag feature: usable at any date from the calendar and a precipitation forecast; "
                    "the dashboard's live planner loads this file"}
    with open(os.path.join(md, "params.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    train._log(_path("final_runs.csv", trial), {"name": NOLAG, "mae": info["test_mae"], "rmse": info["test_rmse"],
                                                "seconds": info["seconds_fit"], "n_iter": info["n_iter"],
                                                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log(f"  {NOLAG} 2025 MAE {info['test_mae']:.4f} RMSE {info['test_rmse']:.4f} (fit {sec:.0f}s, {m.n_iter_} iters) -> {_rel(md)}")
    return out


# --- evaluation of every method ----------------------------------------------------------------------------
def _gap_rows(y, pred, gap, base):
    err = np.abs(pred - y)
    ok = ~np.isnan(err)
    s = pd.DataFrame({"ae": err[ok], "se": err[ok] ** 2, "g": gap[ok]}).groupby("g").agg(mae=("ae", "mean"), mse=("se", "mean"), n=("ae", "size"))
    return [{**base, "group_type": "gap_days", "group_value": str(int(g)), "mae": r["mae"], "rmse": float(np.sqrt(r["mse"])),
             "n_rows": int(r["n"])} for g, r in s.iterrows()]


def evaluate_all(df, zi, Y, model, info, doc, nolag_pred, trial=False, log=print):
    """Run recursive, proxy and the plain baselines, join the references, write latency/test.csv and
    latency/predictions_2025.parquet, and return the summary dict."""
    m25 = (df["fold"] == TEST_FOLD).to_numpy()
    idx = np.flatnonzero(m25)
    y = df["y"].to_numpy()
    preds = {}
    log("recursive:")
    rec, gap, warm = recursive_predict(df, zi, Y, model, info, log)
    preds["recursive"] = rec
    log("proxy lags, baselines ...")
    preds["proxy_lags"], preds["seasonal_52w"], g = proxy_predict(df, zi, Y, model, info, m25)
    preds["profile_2024"] = profile_predict(df, m25)
    preds["four_week_avg"] = np.where(m25, df["mean_w1_4"].to_numpy(dtype="float64"), np.nan)
    stored = np.full(len(df), np.nan)
    stored[idx] = _stored_main(df.loc[m25], doc)
    preds["hgb2"] = stored
    t = df.loc[m25, ["zone_id", "bin_start", "_k"]].copy()
    t["zone_id"] = t["zone_id"].astype(int)
    nl = nolag_pred.merge(t.assign(_i=idx), on=["zone_id", "bin_start", "_k"], how="inner")
    if len(nl) != len(idx):
        raise RuntimeError(f"nolag predictions match {len(nl):,} of {len(idx):,} 2025 rows")
    v = np.full(len(df), np.nan)
    v[nl["_i"].to_numpy()] = nl["y_pred"].to_numpy(dtype="float64")
    preds[NOLAG] = v

    rows, summary = [], {}
    frame25 = df.loc[m25]
    for name in METHODS:
        ws = WEATHER if name in MODEL_METHODS else "none"
        p = preds[name][idx]
        r = ev.metric_rows(frame25, p, name, H, ws, "test")
        base = {"model": name, "horizon": H, "weather_source": ws, "split": "test"}
        if name == "recursive" and warm is not None:
            wi, wp, wg = warm
            keep = m25[wi]                                  # warm-up days inside 2025 only
            r += _gap_rows(np.concatenate([y[idx], y[wi[keep]]]), np.concatenate([p, wp[keep]]), np.concatenate([gap[idx], wg[keep]]), base)
        elif name != "hgb2":
            r += _gap_rows(y[idx], p, gap[idx], base)
        rows += r
        summary[name] = {"mae": round(r[0]["mae"], 4), "rmse": round(r[0]["rmse"], 4), "n_rows": r[0]["n_rows"], "deployable": DEPLOYABLE[name]}
    _save_metrics(rows, "test", trial)
    out = pd.DataFrame({"zone_id": frame25["zone_id"].astype(int).values, "bin_start": frame25["bin_start"].values,
                        "_k": frame25["_k"].values, "y_true": frame25["y"].astype("float32").values, "gap_days": gap[idx].astype("int16")})
    for name in METHODS:
        out[f"y_pred_{name}"] = preds[name][idx].astype("float32")
    out.to_parquet(_path("predictions_2025.parquet", trial), index=False)
    summary = {"methods": summary, "growth_factor_by_month": {str(k): round(v, 4) for k, v in g.items()},
               "release_rule": "targets in month m use counts known to the last day of month m-2",
               "main_model": doc["horizons"]["h96"]["name"], "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(_path("summary.json", trial), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log(f"  wrote {_rel(_path('test.csv', trial))}, {_rel(_path('predictions_2025.parquet', trial))}, summary.json")
    return summary


# --- tables and figures ------------------------------------------------------------------------------------
def compare(trial=False):
    """One row per method: 2025 MAE / RMSE, change against the main model with true lags, deployable or not."""
    t = load_metrics("test", trial)
    t = t[(t["group_type"] == "all") & (t["split"] == "test")].set_index("model").reindex(METHODS)
    ref = t.loc["hgb2", "mae"]
    out = pd.DataFrame({"method": [LABELS[m] for m in t.index], "mae": t["mae"].round(4), "rmse": t["rmse"].round(4),
                        "vs_true_lags_%": (100 * (t["mae"] / ref - 1)).round(2), "deployable": [DEPLOYABLE[m] for m in t.index]}, index=t.index)
    return out


def by_group(group_type, trial=False):
    t = load_metrics("test", trial)
    t = t[(t["group_type"] == group_type) & (t["split"] == "test")]
    p = t.pivot_table(index="group_value", columns="model", values="mae")
    try:
        p.index = pd.to_numeric(p.index).astype(int)
    except (ValueError, TypeError):
        pass
    return p.sort_index()[[m for m in METHODS if m in p.columns]]


def cv_table(trial=False):
    v = load_metrics("validation", trial)
    v = v[(v["group_type"] == "all")].pivot_table(index="model", columns="split", values="mae")
    return v.round(4)


def plot_overall(trial=False):
    c = compare(trial).sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(c) + 1.2))
    bars = ax.barh(c["method"], c["mae"], color=[COLORS[m] for m in c.index], height=0.66, edgecolor="white")
    for b, deployable in zip(bars, c["deployable"]):
        if not deployable:
            b.set_hatch("//")
        ax.annotate(f"{b.get_width():.3f}", (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("2025 MAE, pickups per zone per 15 min (1 day ahead)")
    ax.set_title("Deployment under TLC data latency: hatched bars need counts that do not exist at forecast time")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_gap(trial=False):
    p = by_group("gap_days", trial)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for m in p.columns:
        ax.plot(p.index, p[m], label=LABELS[m], color=COLORS[m], marker="." if m == "recursive" else None, lw=1.6)
    ref = compare(trial).loc["hgb2", "mae"]
    ax.axhline(ref, color=COLORS["hgb2"], ls="--", lw=1, label=LABELS["hgb2"])
    ax.set_xlabel("days between the last known count and the target day")
    ax.set_ylabel("MAE")
    ax.set_title("Error by data gap (recursive includes the warm-up days of each monthly run)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_month(trial=False):
    p = by_group("month", trial)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for m in p.columns:
        ax.plot(p.index, p[m], label=LABELS[m], color=COLORS[m], marker="o", ms=3, lw=1.4, ls="--" if not DEPLOYABLE[m] else "-")
    ax.set_xlabel("month of 2025")
    ax.set_ylabel("MAE")
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def save_fig(fig, name, trial=False):
    d = _path("figures", trial)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.show()
