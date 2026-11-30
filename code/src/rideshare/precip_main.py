"""The precipitation-only h = 96 model as the main model (notebooks in 12_precip_main/).

11b adopted it under the rule written before 2025 was scored: its 2024 4-fold mean MAE is below the locked hgb2
with every forecast column. It was designed after the 2025 results of the original versions were seen (11a), so
the report keeps both: the original main model and this one.

Nothing earlier is retrained or rewritten. register() only adds files:
  models/h96/<kind>_fc24p/            copy of weather_followup/precip_only/model/
  features/predictions_2025_v2.parquet the old merged predictions plus the column y_pred_<kind>_fc24p
  models/main_model.json              which model and prediction column is the main one at each horizon
(TRIAL: models/_trial/... and predictions/_trial/predictions_2025_v2.parquet). activate() points the showcase
charts at this model, its metrics (kept in weather_followup/precip_only/) and the figure folder
figures/model_showcase_precip/.
"""
import json
import os
import shutil
from datetime import datetime, timezone

import pandas as pd

from . import evaluate as ev
from . import showcase as sc
from . import weather_followup as wf
from .config import DRIVE_ROOT
from .features import HORIZONS


def decision(trial=False):
    with open(wf._path("decision.json", trial), encoding="utf-8") as f:
        return json.load(f)


def model_info(trial=False):
    with open(os.path.join(wf.run_dir(trial), "model", "params.json"), encoding="utf-8") as f:
        return json.load(f)


def name(trial=False):
    return f"{model_info(trial)['model']}_{wf.VARIANT}"


def old_predictions_path(trial=False):
    return (os.path.join(ev.out_dir("predictions", trial), "predictions_2025.parquet") if trial
            else os.path.join(DRIVE_ROOT, "features", "predictions_2025.parquet"))


def predictions_path(trial=False):
    return (os.path.join(ev.out_dir("predictions", trial), "predictions_2025_v2.parquet") if trial
            else os.path.join(DRIVE_ROOT, "features", "predictions_2025_v2.parquet"))


def main_model_path(trial=False):
    return os.path.join(ev.out_dir("models", trial), "main_model.json")


def _rel(p):
    return os.path.relpath(p, DRIVE_ROOT).replace(os.sep, "/")


def register(trial=False, log=print):
    """Add the three files above; a file that already exists is left as it is."""
    dec = decision(trial)
    if not dec["adopted"]:
        raise RuntimeError("11b did not adopt the precipitation-only model (decision.json)")
    info, n = model_info(trial), name(trial)
    if info["model"] != sc.main_kind(trial):
        raise RuntimeError(f"11b fitted {info['model']}, but the main h = 96 model kind is {sc.main_kind(trial)}")
    col = f"y_pred_{n}"

    dst = os.path.join(ev.out_dir("models", trial), "h96", n)
    if os.path.exists(dst):
        log(f"  skip {_rel(dst)} (exists)")
    else:
        shutil.copytree(os.path.join(wf.run_dir(trial), "model"), dst)
        log(f"  copied model -> {_rel(dst)}")

    target = predictions_path(trial)
    if os.path.exists(target):
        log(f"  skip {_rel(target)} (exists)")
    else:
        old = pd.read_parquet(old_predictions_path(trial))
        key = old.assign(_b=sc._naive(old["bin_start"]))
        key["_k"] = key.groupby(["zone_id", "_b", "horizon"]).cumcount()     # the repeated DST hour
        p = pd.read_parquet(wf._path("predictions_2025.parquet", trial))
        p = pd.DataFrame({"zone_id": p["zone_id"].astype(key["zone_id"].dtype), "_b": sc._naive(p["bin_start"]),
                          "_k": p["_k"], "horizon": 96, "_y": p["y_true"], col: p["y_pred"]})
        out = key.merge(p, on=["zone_id", "_b", "_k", "horizon"], how="left")
        hit = out[col].notna()
        if hit.sum() != len(p) or (out.loc[hit, "_y"] != out.loc[hit, "y_true"]).any():
            raise RuntimeError(f"{hit.sum():,} of {len(p):,} rows matched the old merged file, or y_true differs")
        out.drop(columns=["_b", "_k", "_y"]).to_parquet(target, index=False)
        log(f"  wrote {_rel(target)}: {len(out):,} rows, {hit.sum():,} with {col}")

    mp = main_model_path(trial)
    if os.path.exists(mp):
        log(f"  skip {_rel(mp)} (exists)")
    else:
        main = {}
        for h in HORIZONS:
            m = n if h == 96 else sc.main_name(trial, h)
            main[f"h{h}"] = {"name": m, "prediction_column": f"y_pred_{m}", "model_dir": _rel(os.path.join(ev.out_dir("models", trial), f"h{h}", m))}
        main["h96"].update({
            "replaces": f"{info['model']}_fc24", "weather_columns": wf.PRECIP_COLS,
            "validation_mae_2024": dec["variant_validation_mae"], "replaced_validation_mae_2024": dec["reference_validation_mae"],
            "test_mae_2025": round(info["test_mae"], 4), "test_rmse_2025": round(info["test_rmse"], 4),
            "decision": _rel(wf._path("decision.json", trial)),
            "note": "designed after the 2025 results of the original weather versions were seen (11a); "
                    "adopted by a rule that uses 2024 only, written before its 2025 score"})
        doc = {"predictions": _rel(target), "horizons": main,
               "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        log(f"  wrote {_rel(mp)}")
    with open(mp, encoding="utf-8") as f:
        return json.load(f)


def activate():
    """Point the showcase charts at the precipitation-only main model (notebook 10 does not call this)."""
    sc.MAIN.update({"weather": wf.VARIANT, "versions": ("none", "fc24", wf.VARIANT, "an_t"),
                    "predictions": predictions_path, "figures": "model_showcase_precip",
                    "extra_metrics": wf.load_variant_metrics})
