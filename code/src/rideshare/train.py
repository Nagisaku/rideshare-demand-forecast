"""Stage 6: baselines, HistGradientBoosting (Poisson) with 4-fold weekly CV, the locked
configuration, the single 2025 test, the h = 96 weather comparison, and a RandomForest check.

Order (plan 8.3): CV on 2024 folds 0-3 -> lock the best config per horizon in
models/locked_config.json -> refit on all of 2024 -> evaluate 2025 once. A lock is
never changed after it is written unless force=True is passed explicitly.

Every fit is logged in metrics/cv_runs.csv or metrics/final_runs.csv, so a notebook
that is restarted skips the fits already done.
"""
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from . import evaluate as ev
from .features import HORIZONS, WEATHER_BLOCK, feature_columns
from .manifest import describe_runtime

BASELINES = {
    1: {"persistence": "lag_1", "seasonal_naive": "lag_672", "four_week_avg": "mean_w1_4"},
    4: {"persistence": "lag_4", "seasonal_naive": "lag_672", "four_week_avg": "mean_w1_4"},
    96: {"persistence": "lag_96", "seasonal_naive": "lag_672", "four_week_avg": "mean_w1_4"},
}
HGB_FIXED = dict(loss="poisson", max_iter=500, early_stopping=True, validation_fraction=0.1,
                 n_iter_no_change=20, categorical_features="from_dtype", random_state=0)
HGB_GRID = {
    "A": dict(learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0),
    "B": dict(learning_rate=0.10, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0),
    "C": dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0),
    "D": dict(learning_rate=0.05, max_leaf_nodes=127, min_samples_leaf=200, l2_regularization=1.0),
}
# Round 2 (07b, added after the first 2025 test): every round-1 HGB fit at h = 96 used all 500
# iterations in 2024 CV, so the locked config is refit with a higher cap and the same early stopping.
# Model name "hgb2"; whether it replaces round 1 is decided by 2024 4-fold MAE only (round2_decision).
HGB2_FIXED = {**HGB_FIXED, "max_iter": 2000}
HGB_KINDS = ("hgb", "hgb2")
# RF: each tree sees a 20% bootstrap sample of the training rows (max_samples), recorded in params.json
RF_FIXED = dict(n_estimators=100, max_samples=0.2, max_features=0.5, bootstrap=True, n_jobs=-1, random_state=0)
RF_GRID = {
    "r1": dict(max_depth=20, min_samples_leaf=50),
    "r2": dict(max_depth=None, min_samples_leaf=20),
}
RF_TUNE_FOLD = 1            # plan 8.3: RF tunes its few settings on fold 1 only


def weather_label(h, weather):
    return WEATHER_BLOCK[h] if weather == "default" else weather


def model_columns(h, weather="default"):
    return feature_columns(h, weather)


def frame_columns(h):
    """Every column a notebook needs to load for horizon h (all weather variants used at that horizon)."""
    cols = feature_columns(h) + list(BASELINES[h].values())
    if h == 96:
        cols += feature_columns(96, "an_t")
    return list(dict.fromkeys(cols))


def _X(df, cols, kind):
    X = df[cols]
    if kind == "rf":    # RF has no categorical support: use the category codes (-1 = missing)
        X = X.copy()
        for c in X.columns:
            if isinstance(X[c].dtype, pd.CategoricalDtype):
                X[c] = X[c].cat.codes.astype("float32")
    return X


def _new_model(kind, params):
    if kind in HGB_KINDS:
        return HistGradientBoostingRegressor(**_fixed(kind), **params)
    return RandomForestRegressor(**RF_FIXED, **params)


def _fixed(kind):
    return {"hgb": HGB_FIXED, "hgb2": HGB2_FIXED}.get(kind, RF_FIXED)


def _fit(kind, params, X, y):
    t0 = time.time()
    m = _new_model(kind, params).fit(X, y)
    return m, time.time() - t0


def _log(path, rec):
    df = pd.DataFrame([rec])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def _runs(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def cv_log_path(trial=False):
    return os.path.join(ev.out_dir("metrics", trial), "cv_runs.csv")


def final_log_path(trial=False):
    return os.path.join(ev.out_dir("metrics", trial), "final_runs.csv")


def lock_path(trial=False):
    return os.path.join(ev.out_dir("models", trial), "locked_config.json")


# --- baselines ---------------------------------------------------------------
def run_baselines(df, h, trial=False, log=print):
    """Three baselines for horizon h on folds 0-3 (+ cv_mean) and on 2025; 2025 predictions saved."""
    val, test = [], []
    for name, col in BASELINES[h].items():
        for k in range(4):
            part = df[df["fold"] == k]
            val += ev.metric_rows(part, part[col], name, h, "none", f"fold{k}")
        part = df[df["fold"] == ev.TEST_FOLD]
        test += ev.metric_rows(part, part[col], name, h, "none", "test")
        ev.save_predictions(part, part[col], name, h, trial)
    val += ev.cv_mean_rows(val)
    ev.save_metrics(val, "validation", trial)
    ev.save_metrics(test, "test", trial)
    log(f"h={h}: baselines written ({len(val)} validation rows, {len(test)} test rows)")


# --- cross-validation --------------------------------------------------------
def run_cv(df, h, weather="default", configs=None, kind="hgb", folds=(0, 1, 2, 3), trial=False, log=print):
    """Fit every (config, fold) not yet in metrics/cv_runs.csv; write fold metrics and, when all 4 folds exist, cv_mean."""
    configs = configs if configs is not None else (HGB_GRID if kind in HGB_KINDS else RF_GRID)
    wl = weather_label(h, weather)
    cols = model_columns(h, weather)
    path = cv_log_path(trial)
    for cid, params in configs.items():
        for k in folds:
            done = _runs(path)
            if not done.empty and ((done["model"] == kind) & (done["config"] == cid) & (done["horizon"] == h)
                                   & (done["weather_source"] == wl) & (done["fold"] == k)).any():
                log(f"  skip {kind}:{cid} h={h} {wl} fold{k} (done)")
                continue
            tr = df["fold"].between(0, 3) & (df["fold"] != k)
            va = df["fold"] == k
            m, sec = _fit(kind, params, _X(df[tr], cols, kind), df.loc[tr, "y"])
            pred = m.predict(_X(df[va], cols, kind))
            rows = ev.metric_rows(df[va], pred, f"{kind}:{cid}", h, wl, f"fold{k}")
            ev.save_metrics(rows, "validation", trial)
            rec = {"model": kind, "config": cid, "horizon": h, "weather_source": wl, "fold": k,
                   "mae": rows[0]["mae"], "rmse": rows[0]["rmse"], "n_train": int(tr.sum()), "n_val": int(va.sum()),
                   "seconds": round(sec, 1), "n_iter": int(getattr(m, "n_iter_", 0) or 0),
                   "params": json.dumps(params), "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            _log(path, rec)
            log(f"  {kind}:{cid} h={h} {wl} fold{k}: MAE {rec['mae']:.4f} RMSE {rec['rmse']:.4f} "
                f"({rec['seconds']:.0f}s, {rec['n_iter']} iters)")
        _write_cv_mean(f"{kind}:{cid}", h, wl, trial)
    return cv_table(trial, h=h)


def _write_cv_mean(model, h, wl, trial):
    v = ev.load_metrics("validation", trial)
    v = v[(v["model"] == model) & (v["horizon"] == h) & (v["weather_source"] == wl) & v["split"].str.startswith("fold")]
    rows = ev.cv_mean_rows(v.to_dict("records"))
    if rows:
        ev.save_metrics(rows, "validation", trial)


def cv_table(trial=False, h=None):
    r = _runs(cv_log_path(trial))
    if r.empty:
        return r
    if h is not None:
        r = r[r["horizon"] == h]
    t = r.groupby(["model", "horizon", "weather_source", "config"]).agg(
        folds=("fold", "nunique"), mae=("mae", "mean"), rmse=("rmse", "mean"),
        seconds=("seconds", "sum"), iters=("n_iter", "mean"))
    return t.round(4).sort_values("mae")


# --- lock --------------------------------------------------------------------
def load_locks(trial=False):
    p = lock_path(trial)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def lock_config(h, kind="hgb", weather="default", trial=False, force=False):
    """Pick the config with the lowest validation MAE (4-fold mean for HGB, fold 1 for RF) and write it once."""
    key = f"{kind}_h{h}"
    locks = load_locks(trial)
    if key in locks and not force:
        return locks[key]
    wl = weather_label(h, weather)
    r = _runs(cv_log_path(trial))
    r = r[(r["model"] == kind) & (r["horizon"] == h) & (r["weather_source"] == wl)]
    need = 4 if kind in HGB_KINDS else 1
    t = r.groupby("config").agg(folds=("fold", "nunique"), mae=("mae", "mean"), rmse=("rmse", "mean"))
    t = t[t["folds"] >= need]
    if t.empty:
        raise RuntimeError(f"no {kind} config for h={h} has {need} validated fold(s) yet")
    best = t["mae"].idxmin()
    grid = HGB_GRID if kind in HGB_KINDS else RF_GRID
    locks[key] = {"model": kind, "horizon": h, "weather_source": wl, "config": best, "params": grid[best],
                  "fixed": _fixed(kind),
                  "validation_mae": round(float(t.loc[best, "mae"]), 4), "validation_rmse": round(float(t.loc[best, "rmse"]), 4),
                  "validation_basis": "mean of 2024 folds 0-3" if kind in HGB_KINDS else f"2024 fold {RF_TUNE_FOLD}",
                  "candidates": {c: round(float(v), 4) for c, v in t["mae"].items()},
                  "locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _write_locks(locks, trial)
    return locks[key]


def _write_locks(locks, trial):
    p = lock_path(trial)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(locks, f, indent=1)
    os.replace(p + ".tmp", p)


def round2_decision(h, trial=False):
    """Round 2 replaces round 1 at horizon h only if its 2024 4-fold MAE is lower; 2025 is not looked at.
    Written once to locked_config.json under round2_h<h>."""
    locks = load_locks(trial)
    key = f"round2_h{h}"
    if key in locks:
        return locks[key]
    r1, r2 = locks.get(f"hgb_h{h}"), locks.get(f"hgb2_h{h}")
    if r1 is None or r2 is None:
        raise RuntimeError(f"lock hgb_h{h} and hgb2_h{h} first")
    it = _runs(cv_log_path(trial))
    it = it[(it["model"] == "hgb2") & (it["horizon"] == h) & (it["weather_source"] == r2["weather_source"])]
    locks[key] = {"round1_validation_mae": r1["validation_mae"], "round2_validation_mae": r2["validation_mae"],
                  "round2_cv_iters": [int(x) for x in it.sort_values("fold")["n_iter"]],
                  "adopted": bool(r2["validation_mae"] < r1["validation_mae"]),
                  "rule": "round 2 is the reported main model only if its 2024 4-fold mean MAE is lower than round 1",
                  "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _write_locks(locks, trial)
    return locks[key]


# --- final fit and the single 2025 test --------------------------------------
def final_fit(df, h, weather="default", kind="hgb", trial=False, log=print):
    """Refit the locked config on all of 2024 (folds 0-3), evaluate 2025 once, save model, params and predictions."""
    lock = load_locks(trial).get(f"{kind}_h{h}")
    if lock is None:
        raise RuntimeError(f"lock {kind}_h{h} first (lock_config)")
    wl = weather_label(h, weather)
    name = f"{kind}_{wl}"
    done = _runs(final_log_path(trial))
    if not done.empty and ((done["name"] == name) & (done["horizon"] == h)).any():
        log(f"  skip {name} h={h} (already tested on 2025)")
        return None
    cols = model_columns(h, weather)
    tr, te = df["fold"].between(0, 3), df["fold"] == ev.TEST_FOLD
    m, sec = _fit(kind, lock["params"], _X(df[tr], cols, kind), df.loc[tr, "y"])
    pred = m.predict(_X(df[te], cols, kind))
    rows = ev.metric_rows(df[te], pred, kind, h, wl, "test")
    ev.save_metrics(rows, "test", trial)
    ev.save_predictions(df[te], pred, name, h, trial)
    # the validation rows of the locked config, relabelled with the final model name, so cv_mean and test sit side by side
    v = ev.load_metrics("validation", trial)
    sel = v[(v["model"] == f"{kind}:{lock['config']}") & (v["horizon"] == h) & (v["weather_source"] == wl)]
    if not sel.empty:
        ev.save_metrics(sel.assign(model=kind).to_dict("records"), "validation", trial)
    d = os.path.join(ev.out_dir("models", trial), f"h{h}", name)
    os.makedirs(d, exist_ok=True)
    joblib.dump(m, os.path.join(d, "model.joblib"), compress=3)
    info = {"model": kind, "horizon": h, "weather_source": wl, "config": lock["config"], "params": lock["params"],
            "fixed": lock["fixed"], "features": cols, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "train_rows": "2024 folds 0-3 (2024-01-08 .. 2024-12-31)", "seconds_fit": round(sec, 1),
            "n_iter": int(getattr(m, "n_iter_", 0) or 0), "sklearn": sklearn.__version__, "runtime": describe_runtime(),
            "test_mae": rows[0]["mae"], "test_rmse": rows[0]["rmse"]}
    with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    _log(final_log_path(trial), {"name": name, "model": kind, "horizon": h, "weather_source": wl, "config": lock["config"],
                                 "mae": info["test_mae"], "rmse": info["test_rmse"], "seconds": info["seconds_fit"],
                                 "n_iter": info["n_iter"], "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log(f"  {name} h={h}: 2025 MAE {info['test_mae']:.4f} RMSE {info['test_rmse']:.4f} (fit {sec:.0f}s)")
    return info


def lock_weather_variant(h, weather, trial=False, kind="hgb"):
    """Weather variants reuse the locked HGB settings of the main run (only the weather columns change)."""
    locks = load_locks(trial)
    base = locks.get(f"{kind}_h{h}")
    if base is None:
        raise RuntimeError(f"lock {kind}_h{h} first")
    return {base["config"]: base["params"]}


def run_weather_variant(df, h, weather, trial=False, log=print, kind="hgb"):
    """CV (4 folds, locked settings) + 2025 test for one weather variant; the final fit reuses the main lock."""
    run_cv(df, h, weather, configs=lock_weather_variant(h, weather, trial, kind), kind=kind, trial=trial, log=log)
    return final_fit(df, h, weather, kind, trial, log)
