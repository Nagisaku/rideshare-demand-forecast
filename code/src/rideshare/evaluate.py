"""Stage 6 shared pieces: load the feature table with pandas, evaluation groups,
MAE/RMSE rows in the fixed metrics schema, and the metrics / predictions files.

metrics/<name>.csv columns (plan 8.3, fixed):
    model, horizon, weather_source, split, group_type, group_value, mae, rmse, n_rows
split: fold0..fold3 (2024 validation folds), cv_mean (mean over the 4 folds), test (2025).
"""
import os

import numpy as np
import pandas as pd

from .config import BK_ZONES, DRIVE_ROOT
from .features import EXCLUDED_FOLD, TEST_FOLD

METRIC_COLS = ["model", "horizon", "weather_source", "split", "group_type", "group_value", "mae", "rmse", "n_rows"]
KEY = ["model", "horizon", "weather_source", "split"]
EVAL_COLS = ["zone_id", "bin_start", "fold", "y", "slot_of_day", "dow", "month", "day_type", "special_day",
             "is_rain_an_t", "is_snow_an_t", "temperature_2m_fc24"]
SPECIAL_DAYS = ["none", "new_year", "mlk_day", "presidents_day", "memorial_day", "juneteenth", "independence_day",
                "labor_day", "columbus_day", "veterans_day", "thanksgiving", "christmas", "halloween", "pride",
                "nyc_marathon", "nye", "thanksgiving_eve", "christmas_eve"]
GROUP_TYPES = ["all", "zone", "hour", "dow", "month", "weather", "day_type", "special_day", "fc24_available"]


def out_dir(kind, trial=False):
    """kind: metrics | models | predictions. TRIAL runs write under <kind>/_trial so they never mix with real results."""
    d = os.path.join(DRIVE_ROOT, kind, "_trial") if trial else os.path.join(DRIVE_ROOT, kind)
    os.makedirs(d, exist_ok=True)
    return d


def load_frame(columns, zones=None, root=None):
    """Feature table (both years) with the given columns plus everything evaluation needs; float32 features."""
    root = root or os.path.join(DRIVE_ROOT, "features", "zone_15min")
    cols = list(dict.fromkeys(EVAL_COLS + list(columns)))
    filters = [("zone_id", "in", list(zones))] if zones else None
    df = pd.read_parquet(root, columns=cols, filters=filters)
    df = df[df["fold"] != EXCLUDED_FOLD].reset_index(drop=True)
    for c in df.columns:
        if c in ("zone_id", "special_day", "day_type", "bin_start"):
            continue
        if df[c].dtype.kind in "fiu" and c not in ("fold", "y"):
            df[c] = df[c].astype("float32")
    df["zone_id"] = pd.Categorical(df["zone_id"].astype(int), categories=BK_ZONES)
    df["special_day"] = pd.Categorical(df["special_day"], categories=SPECIAL_DAYS)
    df["y"] = df["y"].astype("float64")
    return add_groups(df)


def add_groups(df):
    df["g_hour"] = (df["slot_of_day"] // 4).astype(int)
    rain, snow = df["is_rain_an_t"] == 1, df["is_snow_an_t"] == 1
    df["g_weather"] = np.where(snow, "snow", np.where(rain, "rain", "dry"))
    df["g_fc24"] = df["temperature_2m_fc24"].notna().astype(int)
    return df


_GROUP_SOURCE = {"zone": "zone_id", "hour": "g_hour", "dow": "dow", "month": "month", "weather": "g_weather",
                 "day_type": "day_type", "special_day": "special_day", "fc24_available": "g_fc24"}


def metric_rows(df, pred, model, horizon, weather_source, split):
    """All group metrics for one prediction vector on the rows of df (same index)."""
    err = pd.Series(np.asarray(pred, dtype="float64"), index=df.index) - df["y"]
    ok = err.notna()
    ae, se = err[ok].abs(), err[ok] ** 2
    base = {"model": model, "horizon": horizon, "weather_source": weather_source, "split": split}
    rows = [{**base, "group_type": "all", "group_value": "all", "mae": ae.mean(),
             "rmse": float(np.sqrt(se.mean())), "n_rows": int(ok.sum())}]
    for gt, col in _GROUP_SOURCE.items():
        g = df.loc[ok, col]
        stats = pd.DataFrame({"ae": ae, "se": se, "y": df.loc[ok, "y"], "g": g}).groupby("g", observed=True).agg(
            mae=("ae", "mean"), mse=("se", "mean"), ybar=("y", "mean"), n=("ae", "size"))
        for gv, r in stats.iterrows():
            rows.append({**base, "group_type": gt, "group_value": str(gv), "mae": r["mae"],
                         "rmse": float(np.sqrt(r["mse"])), "n_rows": int(r["n"])})
        if gt == "zone":
            # On the zero-filled grid every zone has the same number of rows, so the plain equal-weight
            # mean of zone MAEs equals the pooled MAE. "relative" divides each zone's MAE / RMSE by that
            # zone's mean demand before averaging, so quiet zones count as much as busy ones.
            rmse_z = np.sqrt(stats["mse"])
            rows.append({**base, "group_type": "zone_mean", "group_value": "equal_weight",
                         "mae": stats["mae"].mean(), "rmse": float(rmse_z.mean()), "n_rows": int(stats["n"].sum())})
            pos = stats["ybar"] > 0
            rows.append({**base, "group_type": "zone_mean", "group_value": "relative",
                         "mae": float((stats["mae"][pos] / stats["ybar"][pos]).mean()),
                         "rmse": float((rmse_z[pos] / stats["ybar"][pos]).mean()), "n_rows": int(stats["n"][pos].sum())})
    return rows


def cv_mean_rows(rows):
    """Average fold0..fold3 rows into split = cv_mean (same model / horizon / weather / group)."""
    df = pd.DataFrame(rows)
    df = df[df["split"].str.startswith("fold")]
    if df.empty:
        return []
    g = df.groupby(["model", "horizon", "weather_source", "group_type", "group_value"], sort=False)
    out = g.agg(mae=("mae", "mean"), rmse=("rmse", "mean"), n_rows=("n_rows", "sum"), folds=("split", "nunique"))
    out = out[out["folds"] == 4].drop(columns="folds").reset_index()
    out["split"] = "cv_mean"
    return out[METRIC_COLS].to_dict("records")


def save_metrics(rows, name, trial=False):
    """Merge rows into metrics/<name>.csv, replacing earlier rows with the same model/horizon/weather/split."""
    path = os.path.join(out_dir("metrics", trial), f"{name}.csv")
    new = pd.DataFrame(rows)[METRIC_COLS]
    if os.path.exists(path):
        old = pd.read_csv(path, dtype={"group_value": str})
        keys = set(map(tuple, new[KEY].astype(str).values))
        old = old[[tuple(k) not in keys for k in old[KEY].astype(str).values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return path


def load_metrics(name, trial=False):
    path = os.path.join(out_dir("metrics", trial), f"{name}.csv")
    return pd.read_csv(path, dtype={"group_value": str}) if os.path.exists(path) else pd.DataFrame(columns=METRIC_COLS)


def summary(name, trial=False, group_type="all", splits=("cv_mean", "fold1", "test"), include_configs=False, metrics=None):
    """Compact model comparison table: one row per model/horizon/weather, MAE and RMSE per split.
    CV candidates (model names like 'hgb:B') are hidden unless include_configs=True; fold1 is shown
    because RF is validated on fold 1 only. metrics: an already loaded frame to use instead of metrics/<name>.csv."""
    m = load_metrics(name, trial) if metrics is None else metrics
    m = m[(m["group_type"] == group_type) & m["split"].isin(splits)]
    if not include_configs:
        m = m[~m["model"].str.contains(":")]
    if "cv_mean" in splits and "fold1" in splits:   # fold1 only where no cv_mean exists (RF)
        has_cv = set(map(tuple, m.loc[m["split"] == "cv_mean", ["model", "horizon", "weather_source"]].values))
        m = m[(m["split"] != "fold1") | ~m[["model", "horizon", "weather_source"]].apply(tuple, axis=1).isin(has_cv)]
    if m.empty:
        return m
    t = m.pivot_table(index=["horizon", "model", "weather_source"], columns="split", values=["mae", "rmse"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    return t.round(4).sort_index()


def save_predictions(df_test, pred, model, horizon, trial=False):
    """2025 predictions of one model: predictions/2025/h<h>_<model>.parquet (zone_id, bin_start, y_true, y_pred)."""
    d = os.path.join(out_dir("predictions", trial), "2025")
    os.makedirs(d, exist_ok=True)
    out = pd.DataFrame({"zone_id": df_test["zone_id"].astype(int).values, "bin_start": df_test["bin_start"].values,
                        "y_true": df_test["y"].astype("float32").values,
                        "y_pred": np.asarray(pred, dtype="float32")})
    path = os.path.join(d, f"h{horizon}_{model}.parquet")
    out.to_parquet(path, index=False)
    return path


def combine_predictions(trial=False):
    """predictions/2025/*.parquet -> features/predictions_2025.parquet (zone_id, bin_start, horizon, y_true, y_pred_<model>...)."""
    d = os.path.join(out_dir("predictions", trial), "2025")
    frames = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith(".parquet"):
            continue
        h, model = f[:-8].split("_", 1)
        p = pd.read_parquet(os.path.join(d, f)).set_index(["zone_id", "bin_start"])
        frames.setdefault(int(h[1:]), []).append(p["y_pred"].rename(f"y_pred_{model}"))
        frames.setdefault(("y", int(h[1:])), p["y_true"])
    parts = []
    for h in sorted(k for k in frames if isinstance(k, int)):
        w = pd.concat([frames[("y", h)].rename("y_true")] + frames[h], axis=1).reset_index()
        w.insert(2, "horizon", h)
        parts.append(w)
    out = pd.concat(parts, ignore_index=True)
    target = (os.path.join(out_dir("predictions", trial), "predictions_2025.parquet") if trial
              else os.path.join(DRIVE_ROOT, "features", "predictions_2025.parquet"))
    out.to_parquet(target, index=False)
    return target, out.shape


def split_masks(df):
    return {"train_2024": df["fold"].between(0, 3), "test_2025": df["fold"] == TEST_FOLD}
