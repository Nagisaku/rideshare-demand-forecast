"""Spark MLlib models for the main task (h = 96, forecast weather) and experiment G
(training time and validation error against months of 2024 training data). Plan 8.2, 9 G.

Same evaluation rules as train.py: settings are chosen on 2024 fold 1 only (like the sklearn RF),
written once to models/locked_config.json, refit on all of 2024 (folds 0-3) and tested on 2025 once.
Fits are logged in metrics/cv_runs.csv and final_runs.csv (model names mllib_gbt / mllib_rf), so a
restarted notebook skips them. Predictions go through evaluate.metric_rows, so the metric rows are
directly comparable with HGB and the baselines.

Differences from the sklearn models, reported as they are:
  - MLlib GBT has squared or absolute loss only (no Poisson); squared loss is used.
  - MLlib trees do not take missing values: nulls in lag / weather columns are replaced by -999
    (outside every real value range, so a tree can still split them off).
  - Predictions below 0 are set to 0 before scoring (counts cannot be negative); the share clipped
    is logged.
  - zone_id and the other columns with at most 64 distinct values are treated as categorical
    (VectorIndexer fitted once on 2024, maxBins = 64 >= 61 zones).
"""
import json
import os
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, VectorAssembler, VectorIndexer
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import functions as F

from . import evaluate as ev
from . import train
from .config import DRIVE_ROOT, WORK
from .features import EXCLUDED_FOLD, TEST_FOLD, feature_columns
from .manifest import describe_runtime

H = 96
WEATHER = "default"           # fc24, the forecast available at the origin
MISSING = -999.0
TUNE_FOLD = train.RF_TUNE_FOLD     # fold 1, the same fold the sklearn RF was tuned on
GBT_FIXED = dict(lossType="squared", maxBins=64, seed=0, maxMemoryInMB=512)
GBT_GRID = {
    "g1": dict(maxIter=50, maxDepth=6, stepSize=0.1),
    "g2": dict(maxIter=100, maxDepth=8, stepSize=0.1),
}
RF_FIXED = dict(maxBins=64, seed=0, subsamplingRate=0.2, featureSubsetStrategy="onethird", maxMemoryInMB=1024)
RF_GRID = {
    "m1": dict(numTrees=50, maxDepth=10, minInstancesPerNode=50),
    "m2": dict(numTrees=50, maxDepth=14, minInstancesPerNode=20),
}
KINDS = {"mllib_gbt": (GBTRegressor, GBT_FIXED, GBT_GRID), "mllib_rf": (RandomForestRegressor, RF_FIXED, RF_GRID)}
G_MONTHS = (1, 3, 6, 12)          # training rows: 2024 folds except fold 1, months 1..n
G_KIND, G_CONFIG = "mllib_gbt", "g1"   # fixed model for G (BigData guide 1.5: GBT maxIter 50, depth 6, maxBins 64)


def features_local():
    return os.path.join(WORK, "mllib", "features")


def stage_features(log=print):
    """Copy features/zone_15min from Drive to local disk once (Spark reads it many times)."""
    dst = features_local()
    if not os.path.exists(os.path.join(dst, "_COPIED")):
        t0 = time.time()
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(os.path.join(DRIVE_ROOT, "features", "zone_15min"), dst)
        open(os.path.join(dst, "_COPIED"), "w").close()
        log(f"features copied to local disk in {time.time() - t0:.0f}s")
    return dst


def columns(weather=WEATHER):
    return feature_columns(H, weather)


def load_spark_frame(spark, zones=None, weather=WEATHER):
    """Spark rows for 2024 folds 0-3 and 2025: keys, label y, fold, month and the h = 96 feature columns,
    numeric columns cast to double with nulls -> MISSING."""
    cols = columns(weather)
    df = spark.read.parquet(stage_features())
    if zones:
        df = df.filter(F.col("zone_id").isin(list(zones)))
    df = df.filter(F.col("fold") != EXCLUDED_FOLD)
    num = [c for c in cols if c != "special_day"]
    out = df.select("zone_id", "bin_start", "fold", F.month("bin_start").alias("_month"),
                    F.col("y").cast("double").alias("y"), F.col("special_day"),
                    *[F.coalesce(F.col(c).cast("double"), F.lit(MISSING)).alias(f"f_{c}") for c in num])
    return out


def prep_pipeline(train_df, weather=WEATHER):
    """StringIndexer(special_day) -> VectorAssembler -> VectorIndexer, fitted once on 2024 rows."""
    cols = columns(weather)
    inputs = [f"f_{c}" if c != "special_day" else "special_day_idx" for c in cols]
    stages = [StringIndexer(inputCol="special_day", outputCol="special_day_idx", handleInvalid="keep",
                            stringOrderType="alphabetAsc"),
              VectorAssembler(inputCols=inputs, outputCol="raw_features"),
              VectorIndexer(inputCol="raw_features", outputCol="features", maxCategories=64, handleInvalid="keep")]
    return Pipeline(stages=stages).fit(train_df)


def prepare(spark, zones=None, weather=WEATHER, log=print):
    """(prepared DataFrame with 'features', the fitted prep model). Persisted: every fit reuses it."""
    raw = load_spark_frame(spark, zones, weather)
    t0 = time.time()
    prep = prep_pipeline(raw.filter(F.col("fold").between(0, 3)), weather)
    df = prep.transform(raw).select("zone_id", "bin_start", "fold", "_month", "y", "features").persist()
    n = df.count()
    vi = prep.stages[-1]
    log(f"prepared {n:,} rows, {len(vi.categoryMaps)} of {vi.numFeatures} features categorical "
        f"({time.time() - t0:.0f}s)")
    return df, prep


def _model(kind, params):
    cls, fixed, _ = KINDS[kind]
    return cls(featuresCol="features", labelCol="y", predictionCol="pred", **fixed, **params)


def _fit(kind, params, df):
    t0 = time.time()
    m = _model(kind, params).fit(df)
    return m, time.time() - t0


def _scored(m, df, eval_frame):
    """Predictions joined onto the pandas evaluation rows (same index), clipped at 0."""
    # join on (zone, wall-clock epoch seconds): the session time zone is UTC, so both sides carry the same digits
    p = (m.transform(df).select(F.col("zone_id").cast("int").alias("_z"), F.unix_timestamp("bin_start").alias("_t"), "pred")
         .toPandas())
    b = eval_frame["bin_start"]
    if getattr(b.dt, "tz", None) is not None:
        b = b.dt.tz_localize(None)
    e = pd.DataFrame({"_z": eval_frame["zone_id"].astype(int).values,
                      "_t": b.astype("datetime64[s]").astype("int64").values}, index=eval_frame.index)
    j = e.reset_index().merge(p, on=["_z", "_t"], how="left").set_index("index")
    pred = j["pred"].reindex(e.index)
    if pred.isna().any():
        raise RuntimeError(f"{int(pred.isna().sum())} evaluation rows have no prediction")
    return pred.clip(lower=0).values, float((pred < 0).mean())


def _n_iter(kind, params):
    return int(params.get("maxIter", params.get("numTrees", 0)))


# --- tuning on fold 1 -------------------------------------------------------------------------
def tune(df, eval_frame, kind, configs=None, trial=False, log=print):
    """Fit each config on 2024 folds except TUNE_FOLD, score TUNE_FOLD; skip fits already in cv_runs.csv."""
    configs = configs or KINDS[kind][2]
    wl = train.weather_label(H, WEATHER)
    path = train.cv_log_path(trial)
    tr = df.filter(F.col("fold").between(0, 3) & (F.col("fold") != TUNE_FOLD))
    va = df.filter(F.col("fold") == TUNE_FOLD)
    ef = eval_frame[eval_frame["fold"] == TUNE_FOLD]
    for cid, params in configs.items():
        done = train._runs(path)
        if not done.empty and ((done["model"] == kind) & (done["config"] == cid) & (done["horizon"] == H)
                               & (done["weather_source"] == wl) & (done["fold"] == TUNE_FOLD)).any():
            log(f"  skip {kind}:{cid} fold{TUNE_FOLD} (done)")
            continue
        m, sec = _fit(kind, params, tr)
        pred, neg = _scored(m, va, ef)
        rows = ev.metric_rows(ef, pred, f"{kind}:{cid}", H, wl, f"fold{TUNE_FOLD}")
        ev.save_metrics(rows, "validation", trial)
        rec = {"model": kind, "config": cid, "horizon": H, "weather_source": wl, "fold": TUNE_FOLD,
               "mae": rows[0]["mae"], "rmse": rows[0]["rmse"], "n_train": tr.count(), "n_val": len(ef),
               "seconds": round(sec, 1), "n_iter": _n_iter(kind, params), "params": json.dumps(params),
               "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        train._log(path, rec)
        log(f"  {kind}:{cid} fold{TUNE_FOLD}: MAE {rec['mae']:.4f} RMSE {rec['rmse']:.4f} "
            f"({sec:.0f}s, clipped {neg:.2%} below 0)")


def lock(kind, trial=False):
    """Lowest fold-1 MAE, written once to locked_config.json as <kind>_h96."""
    key = f"{kind}_h{H}"
    locks = train.load_locks(trial)
    if key in locks:
        return locks[key]
    wl = train.weather_label(H, WEATHER)
    r = train._runs(train.cv_log_path(trial))
    r = r[(r["model"] == kind) & (r["horizon"] == H) & (r["weather_source"] == wl) & (r["fold"] == TUNE_FOLD)]
    if r.empty:
        raise RuntimeError(f"no {kind} fit on fold {TUNE_FOLD} yet")
    t = r.groupby("config").agg(mae=("mae", "mean"), rmse=("rmse", "mean"))
    best = t["mae"].idxmin()
    _, fixed, grid = KINDS[kind]
    locks[key] = {"model": kind, "horizon": H, "weather_source": wl, "config": best, "params": grid[best],
                  "fixed": fixed, "validation_mae": round(float(t.loc[best, "mae"]), 4),
                  "validation_rmse": round(float(t.loc[best, "rmse"]), 4),
                  "validation_basis": f"2024 fold {TUNE_FOLD}",
                  "candidates": {c: round(float(v), 4) for c, v in t["mae"].items()},
                  "locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    train._write_locks(locks, trial)
    return locks[key]


# --- final fit and the single 2025 test ------------------------------------------------------------
def final_fit(df, eval_frame, kind, prep=None, trial=False, log=print):
    lk = train.load_locks(trial).get(f"{kind}_h{H}")
    if lk is None:
        raise RuntimeError(f"lock {kind}_h{H} first")
    wl = train.weather_label(H, WEATHER)
    name = f"{kind}_{wl}"
    done = train._runs(train.final_log_path(trial))
    if not done.empty and ((done["name"] == name) & (done["horizon"] == H)).any():
        log(f"  skip {name} (already tested on 2025)")
        return None
    tr = df.filter(F.col("fold").between(0, 3))
    te = df.filter(F.col("fold") == TEST_FOLD)
    ef = eval_frame[eval_frame["fold"] == TEST_FOLD]
    m, sec = _fit(kind, lk["params"], tr)
    pred, neg = _scored(m, te, ef)
    rows = ev.metric_rows(ef, pred, kind, H, wl, "test")
    ev.save_metrics(rows, "test", trial)
    ev.save_predictions(ef, pred, name, H, trial)
    v = ev.load_metrics("validation", trial)
    sel = v[(v["model"] == f"{kind}:{lk['config']}") & (v["horizon"] == H) & (v["weather_source"] == wl)]
    if not sel.empty:
        ev.save_metrics(sel.assign(model=kind).to_dict("records"), "validation", trial)
    d = os.path.join(ev.out_dir("models", trial), f"h{H}", name)
    local = os.path.join(WORK, "mllib", "models", name)
    shutil.rmtree(local, ignore_errors=True)
    stages = ([*prep.stages] if prep is not None else []) + [m]
    PipelineModel(stages=stages).save(local)
    shutil.rmtree(os.path.join(d, "spark_model"), ignore_errors=True)
    shutil.copytree(local, os.path.join(d, "spark_model"))
    n_train = tr.count()
    info = {"model": kind, "horizon": H, "weather_source": wl, "config": lk["config"], "params": lk["params"],
            "fixed": lk["fixed"], "features": columns(), "missing_value": MISSING, "loss": "squared" if kind == "mllib_gbt" else "variance",
            "n_train": n_train, "n_test": len(ef), "train_rows": "2024 folds 0-3 (2024-01-08 .. 2024-12-31)",
            "seconds_fit": round(sec, 1), "share_clipped_below_0": round(neg, 5), "spark": df.sparkSession.version,
            "spark_master": df.sparkSession.sparkContext.master, "runtime": describe_runtime(),
            "test_mae": rows[0]["mae"], "test_rmse": rows[0]["rmse"]}
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    train._log(train.final_log_path(trial), {"name": name, "model": kind, "horizon": H, "weather_source": wl,
                                             "config": lk["config"], "mae": info["test_mae"], "rmse": info["test_rmse"],
                                             "seconds": info["seconds_fit"], "n_iter": _n_iter(kind, lk["params"]),
                                             "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log(f"  {name}: 2025 MAE {info['test_mae']:.4f} RMSE {info['test_rmse']:.4f} (fit {sec:.0f}s, clipped {neg:.2%})")
    return info


# --- experiment G: training time and validation error against months of training data -------------------
def g_path(trial=False):
    return os.path.join(ev.out_dir("bench", trial), "G_mllib_scale.csv")


def experiment_g(df, eval_frame, months=G_MONTHS, trial=False, log=print):
    """Fixed GBT (G_CONFIG) trained on months 1..n of 2024 (folds except fold 1), scored on all of fold 1.
    The 12-month point is the same fit as the fold-1 tuning run of G_CONFIG, but it is refit here so every
    point is timed under the same conditions."""
    from .bench import MemorySampler, spark_jvm
    path = g_path(trial)
    params = GBT_GRID[G_CONFIG]
    va = df.filter(F.col("fold") == TUNE_FOLD)
    ef = eval_frame[eval_frame["fold"] == TUNE_FOLD]
    jvm = spark_jvm(df.sparkSession)
    for n in months:
        done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["months"])
        if (done["months"] == n).any():
            log(f"  skip G months={n} (done)")
            continue
        tr = df.filter(F.col("fold").between(0, 3) & (F.col("fold") != TUNE_FOLD) & (F.col("_month") <= n)).persist()
        n_train = tr.count()
        with MemorySampler(jvm) as ms:
            m, sec = _fit(G_KIND, params, tr)
        pred, neg = _scored(m, va, ef)
        rows = ev.metric_rows(ef, pred, f"{G_KIND}:{G_CONFIG}_m{n}", H, train.weather_label(H, WEATHER), f"fold{TUNE_FOLD}")
        rec = {"experiment": "G_mllib_scale", "setting": f"{G_KIND}:{G_CONFIG} {json.dumps(params)}", "months": n,
               "phase": "fit", "run": 1, "seconds": round(sec, 2), "n_train": n_train, "n_val": len(ef),
               "mae": rows[0]["mae"], "rmse": rows[0]["rmse"],
               "relative_mae": next(r["mae"] for r in rows if r["group_type"] == "zone_mean" and r["group_value"] == "relative"),
               "share_clipped_below_0": round(neg, 5), "peak_rss_mb": round(ms.peak_rss / 2 ** 20),
               "peak_machine_used_mb": round(ms.peak_used / 2 ** 20), "memory_basis": "Spark JVM RSS",
               "spark_master": df.sparkSession.sparkContext.master, "runtime": json.dumps(describe_runtime()),
               "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        pd.DataFrame([rec]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        tr.unpersist()
        log(f"  G months={n}: {n_train:,} training rows, fit {sec:.0f}s, fold-1 MAE {rec['mae']:.4f}")
    return pd.read_csv(path)
