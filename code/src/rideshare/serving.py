"""Stage 8, part 1: export zone x day buckets for the serving layer (notebook 09a).

Reads agg/zone_15min/, weather/*.parquet, features/predictions_2025_v2.parquet, metrics/,
weather_followup/precip_only/, bench/, splits/ and models/main_model.json and writes small
files that the server-side loader (FinalProject/serve/loader/load_mongo.py) turns into
MongoDB documents. The heavy reshaping happens here, on the Colab side, so the server only
copies rows. Nothing under the input folders is modified.

serve_export/ (TRIAL: serve_export/_trial/, 2025-01 only)
  zones.parquet              61 rows: zone_id, zone, latitude, longitude, grid_lat, grid_lon, n_total_2024, n_total_2025
  counts_daily.parquet       zone x local date: n_total[96], n_uber[96], n_lyft[96], day_total, dst_gap, dst_fold
  weather_daily.parquet      zone x local date x source: 24-hour arrays of the 4 variables, is_rain[24], is_snow[24], hours_missing
  predictions_daily.parquet  zone x local date x horizon (2025): y_true[96], pred_<model>[96] for every model column
  metrics.parquet            every metrics csv (fixed schema) plus a `file` column
  bench.json                 every bench/*.csv as records plus a `bench_file` column
  calendar.parquet           splits/calendar_2024_2025.csv
  main_model.json            copy of models/main_model.json
  model_nolag/               copy of latency/model/ (model.joblib + params.json) when notebook 13 has run; metrics.parquet then also holds latency/*.csv
  manifest.json              row counts and checks, read back by the loader

Slots are wall-clock 15-minute bins, always 96 per calendar day (03 keeps the DST hours as
flags, not as missing or extra slots). Weather hours are local hours 0-23 mapped to UTC the
same way timeutil.slot_table does (first occurrence of the repeated autumn hour; the
nonexistent spring hour takes the value of the hour that follows it).
"""
import json
import os
import shutil
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NY = ZoneInfo("America/New_York")
SLOTS = 96
WEATHER_VARS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]
SOURCES = {"hrrr_analysis": "analysis", "hrrr_fcst24": "forecast24"}
SNOW_TEMP_C = 1.0
METRIC_COLS = ["model", "horizon", "weather_source", "split", "group_type", "group_value", "mae", "rmse", "n_rows"]
TRIAL_MONTHS = ["2025-01"]


# --- paths -------------------------------------------------------------------
def _root():
    from .config import DRIVE_ROOT      # lazy: config imports pyspark, which the server does not have
    return DRIVE_ROOT


def inputs(root=None):
    root = root or _root()
    return {
        "agg": os.path.join(root, "agg", "zone_15min"),
        "weather": os.path.join(root, "weather"),
        "predictions": os.path.join(root, "features", "predictions_2025_v2.parquet"),
        "metrics": [os.path.join(root, "metrics"), os.path.join(root, "weather_followup", "precip_only"), os.path.join(root, "latency")],
        "nolag_model": os.path.join(root, "latency", "model"),
        "bench": os.path.join(root, "bench"),
        "calendar": os.path.join(root, "splits", "calendar_2024_2025.csv"),
        "main_model": os.path.join(root, "models", "main_model.json"),
        "points": os.path.join(root, "code", "notebooks", "04_weather_hrrr", "brooklyn_zone_points.csv"),
    }


def out_dir(trial=False, root=None):
    root = root or _root()
    d = os.path.join(root, "serve_export", "_trial") if trial else os.path.join(root, "serve_export")
    os.makedirs(d, exist_ok=True)
    return d


def _months_filter(months):
    """pyarrow filter (DNF) for a list of 'YYYY-MM' on the year/month columns; None = everything."""
    if not months:
        return None
    return [[("year", "=", int(m[:4])), ("month", "=", int(m[5:7]))] for m in months]


def _in_months(dates, months):
    """Boolean mask: which of `dates` (Series or Index of dates) fall in the 'YYYY-MM' list; None = all."""
    if not months:
        return np.ones(len(dates), dtype=bool)
    dt = pd.to_datetime(dates)
    ym = dt.dt.strftime("%Y-%m") if isinstance(dt, pd.Series) else dt.strftime("%Y-%m")
    return np.asarray(ym.isin(months), dtype=bool)


# --- helpers -----------------------------------------------------------------
def _write(df, path):
    """Write a DataFrame whose list-valued columns hold numpy arrays, atomically."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path + ".tmp", compression="zstd")
    os.replace(path + ".tmp", path)
    return path


def _nullable_lists(arr2d):
    """2-D float array -> list of per-row lists with NaN as None; a row that is all NaN becomes None."""
    out = []
    for row in arr2d:
        if np.isnan(row).all():
            out.append(None)
        else:
            out.append([None if np.isnan(v) else float(v) for v in row])
    return out


def _reshape_days(df, keys, width, order_col):
    """Sort by keys + order_col and check every key group has exactly `width` rows in order 0..width-1."""
    df = df.sort_values(keys + [order_col]).reset_index(drop=True)
    sizes = df.groupby(keys, sort=False).size()
    if not (sizes == width).all():
        bad = sizes[sizes != width]
        raise ValueError(f"{len(bad)} groups do not have {width} rows, e.g. {bad.head(3).to_dict()}")
    expected = np.tile(np.arange(width), len(sizes))
    if not np.array_equal(df[order_col].to_numpy(), expected):
        raise ValueError(f"{order_col} is not 0..{width - 1} inside every group")
    return df, sizes.index.to_frame(index=False)


# --- counts ------------------------------------------------------------------
def export_counts(agg_dir, out, months=None, log=print):
    cols = ["zone_id", "bin_start", "slot_of_day", "dst_gap", "dst_fold", "n_total", "n_uber", "n_lyft", "year", "month"]
    df = pd.read_parquet(agg_dir, columns=cols, filters=_months_filter(months))
    df["bin_start"] = df["bin_start"].dt.tz_localize(None) if df["bin_start"].dt.tz is not None else df["bin_start"]
    df["date"] = df["bin_start"].dt.normalize()
    df, keys = _reshape_days(df, ["zone_id", "date"], SLOTS, "slot_of_day")
    n = len(keys)
    res = keys.copy()
    for c in ("n_total", "n_uber", "n_lyft"):
        res[c] = list(df[c].to_numpy().astype("int32").reshape(n, SLOTS))
    res["day_total"] = df["n_total"].to_numpy().reshape(n, SLOTS).sum(axis=1).astype("int64")
    res["dst_gap"] = df["dst_gap"].to_numpy().reshape(n, SLOTS).max(axis=1).astype(bool)
    res["dst_fold"] = df["dst_fold"].to_numpy().reshape(n, SLOTS).max(axis=1).astype(bool)
    res["zone_id"] = res["zone_id"].astype("int32")
    res["date"] = pd.to_datetime(res["date"]).dt.date
    path = _write(res, os.path.join(out, "counts_daily.parquet"))
    log(f"  counts_daily: {n:,} zone-days from {len(df):,} slots -> {os.path.basename(path)}")
    return res


# --- weather -----------------------------------------------------------------
def hour_table(start="2024-01-01", end_exclusive="2026-01-01"):
    """One row per local (date, hour): the UTC hour that timeutil.slot_table assigns to that hour's first slot."""
    rows = []
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end_exclusive)
    d = d0
    while d < d1:
        for h in range(24):
            t = datetime(d.year, d.month, d.day, h)
            ts_utc = t.replace(tzinfo=NY, fold=0).astimezone(timezone.utc).replace(tzinfo=None)
            rows.append((pd.Timestamp(d), h, ts_utc))
        d += timedelta(days=1)
    return pd.DataFrame(rows, columns=["date", "hour", "ts_utc"])


def export_weather(weather_dir, out, months=None, log=print):
    hours = hour_table()
    hours = hours[_in_months(hours["date"], months)].copy()
    hours["ts_utc"] = hours["ts_utc"].astype("datetime64[us]")
    parts = []
    for version, source in SOURCES.items():
        w = pd.read_parquet(os.path.join(weather_dir, f"{version}.parquet"), columns=["zone_id", "ts_utc"] + WEATHER_VARS)
        w["ts_utc"] = w["ts_utc"].astype("datetime64[us]")
        m = hours.merge(w, on="ts_utc", how="inner")          # one row per zone x local date x hour
        m, keys = _reshape_days(m, ["zone_id", "date"], 24, "hour")
        n = len(keys)
        res = keys.copy()
        res["source"] = source
        for v in WEATHER_VARS:
            res[v] = _nullable_lists(m[v].to_numpy(dtype="float64").reshape(n, 24))
        p = m["precipitation"].to_numpy(dtype="float64").reshape(n, 24)
        t = m["temperature_2m"].to_numpy(dtype="float64").reshape(n, 24)
        rain = np.where(np.isnan(p), np.nan, (p > 0).astype(float))
        snow = np.where(np.isnan(p) | np.isnan(t), np.nan, ((p > 0) & (t <= SNOW_TEMP_C)).astype(float))
        res["is_rain"] = [None if r is None else [None if v is None else int(v) for v in r] for r in _nullable_lists(rain)]
        res["is_snow"] = [None if r is None else [None if v is None else int(v) for v in r] for r in _nullable_lists(snow)]
        res["hours_missing"] = np.isnan(t).sum(axis=1).astype("int32")
        parts.append(res)
        log(f"  weather_daily[{source}]: {n:,} zone-days, {int(np.isnan(t).sum()):,} missing hours")
    res = pd.concat(parts, ignore_index=True)
    res["zone_id"] = res["zone_id"].astype("int32")
    res["date"] = pd.to_datetime(res["date"]).dt.date
    _write(res, os.path.join(out, "weather_daily.parquet"))
    return res


# --- predictions -------------------------------------------------------------
def export_predictions(path, out, months=None, log=print):
    p = pd.read_parquet(path)
    if p["bin_start"].dt.tz is not None:
        p["bin_start"] = p["bin_start"].dt.tz_localize(None)
    p = p[_in_months(p["bin_start"].dt.normalize(), months)].copy()
    p["date"] = p["bin_start"].dt.normalize()
    p["slot"] = (p["bin_start"].dt.hour * 4 + p["bin_start"].dt.minute // 15).astype("int16")
    p, keys = _reshape_days(p, ["zone_id", "date", "horizon"], SLOTS, "slot")
    n = len(keys)
    res = keys.copy()
    res["y_true"] = list(p["y_true"].to_numpy().astype("float32").reshape(n, SLOTS))
    models = [c[len("y_pred_"):] for c in p.columns if c.startswith("y_pred_")]
    for m in models:
        res[f"pred_{m}"] = _nullable_lists(p[f"y_pred_{m}"].to_numpy(dtype="float64").reshape(n, SLOTS))
    res["zone_id"] = res["zone_id"].astype("int32")
    res["horizon"] = res["horizon"].astype("int16")
    res["date"] = pd.to_datetime(res["date"]).dt.date
    _write(res, os.path.join(out, "predictions_daily.parquet"))
    have = {m: int(res[f"pred_{m}"].notna().sum()) for m in models}
    log(f"  predictions_daily: {n:,} zone-day-horizons from {len(p):,} rows; models with data: "
        + ", ".join(f"{m} ({v:,})" for m, v in have.items() if v))
    return res


# --- small tables ------------------------------------------------------------
def export_metrics(dirs, out, log=print):
    frames = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".csv"):
                continue
            df = pd.read_csv(os.path.join(d, f), dtype={"group_value": str})
            if not set(METRIC_COLS) <= set(df.columns):
                continue
            df = df[METRIC_COLS].copy()
            df["file"] = os.path.relpath(os.path.join(d, f), _root()).replace(os.sep, "/")
            frames.append(df)
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=METRIC_COLS + ["file"])
    res["horizon"] = res["horizon"].astype("int16")
    res["n_rows"] = res["n_rows"].astype("int64")
    _write(res, os.path.join(out, "metrics.parquet"))
    log(f"  metrics: {len(res):,} rows from {len(frames)} files")
    return res


def export_bench(bench_dir, out, log=print):
    records = []
    if os.path.isdir(bench_dir):
        for f in sorted(os.listdir(bench_dir)):
            if f.endswith(".csv"):
                df = pd.read_csv(os.path.join(bench_dir, f))
                df.insert(0, "bench_file", f[:-4])          # the csvs have their own "experiment" column
                records.extend(json.loads(df.to_json(orient="records", date_format="iso")))
    with open(os.path.join(out, "bench.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False)
    log(f"  bench: {len(records):,} rows")
    return records


def export_nolag_model(model_dir, out, log=print):
    """latency/model/ (the lag-free model of notebook 13) -> serve_export/model_nolag/ for the dashboard's live
    planner; None when notebook 13 has not run yet."""
    src = os.path.join(model_dir, "model.joblib")
    if not os.path.exists(src):
        log("  model_nolag: latency/model/ not found (notebook 13 not run); skipped")
        return None
    dst = os.path.join(out, "model_nolag")
    os.makedirs(dst, exist_ok=True)
    for f in ("model.joblib", "params.json"):
        shutil.copyfile(os.path.join(model_dir, f), os.path.join(dst, f))
    with open(os.path.join(dst, "params.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    log(f"  model_nolag: copied ({os.path.getsize(src) / 1e6:.1f} MB, 2025 MAE {info.get('test_mae', float('nan')):.4f})")
    return {"model": info.get("model"), "features": info.get("features"), "test_mae_2025": info.get("test_mae"),
            "sklearn": info.get("sklearn"), "size_mb": round(os.path.getsize(src) / 1e6, 2)}


def export_zones(points_csv, weather_dir, counts, out, log=print):
    z = pd.read_csv(points_csv)[["zone_id", "zone", "latitude", "longitude"]]
    grid = pd.read_parquet(os.path.join(weather_dir, "hrrr_analysis.parquet"), columns=["zone_id", "grid_lat", "grid_lon"])
    grid = grid.drop_duplicates("zone_id")
    z = z.merge(grid, on="zone_id", how="left")
    c = counts.assign(year=pd.to_datetime(counts["date"]).dt.year)
    tot = c.pivot_table(index="zone_id", columns="year", values="day_total", aggfunc="sum").fillna(0)
    for y in (2024, 2025):
        z[f"n_total_{y}"] = z["zone_id"].map(tot[y] if y in tot.columns else {}).fillna(0).astype("int64")
    z["zone_id"] = z["zone_id"].astype("int32")
    _write(z.sort_values("zone_id"), os.path.join(out, "zones.parquet"))
    log(f"  zones: {len(z)} rows")
    return z


def export_calendar(path, out, log=print):
    cal = pd.read_csv(path)
    cal["date"] = pd.to_datetime(cal["date"]).dt.date
    _write(cal, os.path.join(out, "calendar.parquet"))
    log(f"  calendar: {len(cal)} days")
    return cal


# --- driver and checks -------------------------------------------------------
def run(trial=False, root=None, log=print):
    paths = inputs(root)
    out = out_dir(trial, root)
    months = TRIAL_MONTHS if trial else None
    log(f"export -> {out}" + (f"  (months {months})" if months else ""))
    counts = export_counts(paths["agg"], out, months, log)
    weather = export_weather(paths["weather"], out, months, log)
    preds = export_predictions(paths["predictions"], out, months, log)
    metrics = export_metrics(paths["metrics"], out, log)
    bench = export_bench(paths["bench"], out, log)
    zones = export_zones(paths["points"], paths["weather"], counts, out, log)
    cal = export_calendar(paths["calendar"], out, log)
    shutil.copyfile(paths["main_model"], os.path.join(out, "main_model.json"))
    nolag = export_nolag_model(paths["nolag_model"], out, log)
    checks = check(out, paths, months, counts, weather, preds)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trial": trial, "months": months,
        "rows": {"zones": len(zones), "counts_daily": len(counts), "weather_daily": len(weather),
                 "predictions_daily": len(preds), "metrics": len(metrics), "bench": len(bench), "calendar": len(cal)},
        "models": sorted(c[len("pred_"):] for c in preds.columns if c.startswith("pred_")),
        "nolag_model": nolag,
        "checks": checks,
        "files": {f: round(os.path.getsize(os.path.join(out, f)) / 1e6, 2) for f in sorted(os.listdir(out))
                  if os.path.isfile(os.path.join(out, f)) and not f.endswith(".tmp")},
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)
    return manifest


def update_export(trial=False, root=None, log=print):
    """09b: refresh only what notebook 13 adds to an existing export: metrics.parquet (now including
    latency/*.csv), model_nolag/ and a patched manifest.json. Every other file stays as 09a wrote it,
    so 09a does not have to be rerun. TRIAL reads latency/_trial/ and patches serve_export/_trial/."""
    paths = inputs(root)
    out = out_dir(trial, root)
    mp = os.path.join(out, "manifest.json")
    if not os.path.exists(mp):
        raise RuntimeError(f"no manifest.json in {out}: run 09a first")
    with open(mp, encoding="utf-8") as fh:
        manifest = json.load(fh)
    lat = os.path.join(root or _root(), "latency", *(["_trial"] if trial else []))
    metrics_dirs = [d for d in paths["metrics"] if os.path.basename(d) != "latency"] + [lat]
    log(f"update -> {out}")
    metrics = export_metrics(metrics_dirs, out, log)
    nolag = export_nolag_model(os.path.join(lat, "model"), out, log)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["rows"]["metrics"] = len(metrics)
    manifest["metrics_files"] = {k: int(v) for k, v in metrics.groupby("file").size().items()}
    manifest["nolag_model"] = nolag
    manifest["files"] = {f: round(os.path.getsize(os.path.join(out, f)) / 1e6, 2) for f in sorted(os.listdir(out))
                         if os.path.isfile(os.path.join(out, f)) and not f.endswith(".tmp")}
    manifest.setdefault("updates", []).append({"at": now, "by": "09b", "metrics_rows": len(metrics), "nolag_model": nolag is not None})
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)
    log(f"  manifest.json patched (generated_at {manifest.get('generated_at')} kept; update {now})")
    return manifest


def check(out, paths, months, counts, weather, preds):
    """Reconciliation that does not trust the reshaping: recount one zone-day from agg/ and compare
    every 2025 y_true array with the counts array of the same zone-day."""
    res = {}
    days = pd.to_datetime(counts["date"]).nunique()
    res["counts_rows_ok"] = len(counts) == 61 * days
    res["weather_rows_ok"] = len(weather) == 2 * 61 * days
    res["days"] = int(days)
    # one zone-day recounted straight from agg/
    rng = np.random.default_rng(int(datetime.now().timestamp()))
    r = counts.iloc[int(rng.integers(len(counts)))]
    d = pd.Timestamp(r["date"])
    raw = pd.read_parquet(paths["agg"], columns=["zone_id", "bin_start", "slot_of_day", "n_total"],
                          filters=[[("zone_id", "=", int(r["zone_id"])), ("year", "=", d.year), ("month", "=", d.month)]])
    raw = raw[raw["bin_start"].dt.normalize() == d].sort_values("slot_of_day")
    res["spot_check"] = {"zone_id": int(r["zone_id"]), "date": str(d.date()),
                         "agg_rows": int(len(raw)), "array_sum": int(np.sum(r["n_total"])), "agg_sum": int(raw["n_total"].sum()),
                         "equal": bool(len(raw) == SLOTS and np.array_equal(raw["n_total"].to_numpy(), np.asarray(r["n_total"])))}
    # 2025 y_true == counts n_total, per zone-day, for h = 96
    p = preds[preds["horizon"] == 96][["zone_id", "date", "y_true"]]
    c = counts[["zone_id", "date", "n_total"]]
    m = p.merge(c, on=["zone_id", "date"], how="left")
    eq = [b is not None and np.array_equal(np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")) for a, b in zip(m["y_true"], m["n_total"])]
    res["y_true_matches_counts"] = {"zone_days": int(len(m)), "equal": int(sum(eq)), "ok": bool(all(eq))}
    # forecast weather gaps
    fc = weather[weather["source"] == "forecast24"]
    res["forecast24_missing_hours_per_zone"] = int(fc.groupby("zone_id")["hours_missing"].sum().max()) if len(fc) else None
    return res


def summary_table(manifest):
    rows = [(k, v) for k, v in manifest["rows"].items()]
    return pd.DataFrame(rows, columns=["file", "rows"])
