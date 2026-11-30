"""Load the serving export (data/export/, written by Colab notebook 09a) into MongoDB.

Usage inside the compose project:
  docker compose run --rm loader --check            # connection, export inventory, manifest
  docker compose run --rm loader --month 2025-01    # one month of the daily collections (sizing)
  docker compose run --rm loader --all              # everything
  docker compose run --rm loader --all --replace    # drop the collections first, then load
  docker compose run --rm loader --wipe             # drop every collection the loader owns

Collections (planning/Server_Deployment_Plan_20261103.md section 3):
  zones              _id = zone_id
  counts_15min       _id = "<zone>_<date>",            n_total[96] n_uber[96] n_lyft[96] day_total dst_gap dst_fold
  weather_hourly     _id = "<zone>_<date>_<source>",   24-hour arrays, is_rain[24] is_snow[24] hours_missing
  predictions_2025   _id = "<zone>_<date>_h<horizon>", y_true[96] pred.<model>[96]
  metrics, bench     one document per row
  calendar           _id = "<date>"
  main_model         _id = "main"
  meta               _id = "load": manifest of the export plus the load result
Dates are BSON dates at 00:00 UTC that stand for New York calendar dates. Writes are
upserts by _id, so a rerun is idempotent and --month runs can be stacked.
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from pymongo import ASCENDING, MongoClient, ReplaceOne

EXPORT = Path(os.environ.get("EXPORT_DIR", "/data/export"))
OWNED = ["zones", "counts_15min", "weather_hourly", "predictions_2025", "metrics", "bench", "calendar", "main_model", "meta"]
BATCH = 2000


# --- helpers -----------------------------------------------------------------
def to_date(d):
    """date / Timestamp / 'YYYY-MM-DD' -> datetime at 00:00 UTC (BSON date)."""
    if isinstance(d, str):
        d = date.fromisoformat(d)
    if isinstance(d, pd.Timestamp):
        d = d.date()
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def clean(v):
    """pandas / numpy scalars and arrays -> plain Python with NaN as None."""
    if v is None:
        return None
    if isinstance(v, float):
        return None if math.isnan(v) else v
    if hasattr(v, "tolist"):               # numpy scalar or array
        v = v.tolist()
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (pd.Timestamp, date, datetime)):
        return to_date(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def in_month(dates, month):
    if not month:
        return pd.Series(True, index=dates.index)
    return pd.to_datetime(dates).dt.strftime("%Y-%m") == month


def upsert(coll, docs, log):
    """Bulk ReplaceOne upserts by _id in batches; returns (upserted, modified)."""
    up = mod = 0
    batch = []
    for d in docs:
        batch.append(ReplaceOne({"_id": d["_id"]}, d, upsert=True))
        if len(batch) >= BATCH:
            r = coll.bulk_write(batch, ordered=False)
            up += r.upserted_count; mod += r.modified_count
            batch = []
    if batch:
        r = coll.bulk_write(batch, ordered=False)
        up += r.upserted_count; mod += r.modified_count
    log(f"  {coll.name}: upserted {up:,}, replaced {mod:,}")
    return up, mod


# --- per-collection writers --------------------------------------------------
def load_zones(db, log):
    z = pd.read_parquet(EXPORT / "zones.parquet")
    docs = [{"_id": int(r.zone_id), "zone_id": int(r.zone_id), "zone": r.zone,
             "latitude": float(r.latitude), "longitude": float(r.longitude),
             "grid_lat": clean(r.grid_lat), "grid_lon": clean(r.grid_lon),
             "n_total_2024": int(r.n_total_2024), "n_total_2025": int(r.n_total_2025)} for r in z.itertuples()]
    return upsert(db.zones, docs, log)


def load_counts(db, log, month=None):
    df = pd.read_parquet(EXPORT / "counts_daily.parquet")
    df = df[in_month(df["date"], month)]

    def docs():
        for r in df.itertuples():
            d = to_date(r.date)
            yield {"_id": f"{int(r.zone_id)}_{d:%Y-%m-%d}", "zone_id": int(r.zone_id), "date": d,
                   "n_total": clean(r.n_total), "n_uber": clean(r.n_uber), "n_lyft": clean(r.n_lyft),
                   "day_total": int(r.day_total), "dst_gap": bool(r.dst_gap), "dst_fold": bool(r.dst_fold)}
    out = upsert(db.counts_15min, docs(), log)
    db.counts_15min.create_index([("zone_id", ASCENDING), ("date", ASCENDING)], unique=True)
    db.counts_15min.create_index([("date", ASCENDING)])
    return out


def load_weather(db, log, month=None):
    df = pd.read_parquet(EXPORT / "weather_daily.parquet")
    df = df[in_month(df["date"], month)]
    vars_ = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_rain", "is_snow"]

    def docs():
        for r in df.itertuples():
            d = to_date(r.date)
            doc = {"_id": f"{int(r.zone_id)}_{d:%Y-%m-%d}_{r.source}", "zone_id": int(r.zone_id), "date": d,
                   "source": r.source, "hours_missing": int(r.hours_missing)}
            for v in vars_:
                doc[v] = clean(getattr(r, v))
            yield doc
    out = upsert(db.weather_hourly, docs(), log)
    db.weather_hourly.create_index([("zone_id", ASCENDING), ("date", ASCENDING), ("source", ASCENDING)], unique=True)
    db.weather_hourly.create_index([("source", ASCENDING), ("date", ASCENDING)])
    return out


def load_predictions(db, log, month=None):
    df = pd.read_parquet(EXPORT / "predictions_daily.parquet")
    df = df[in_month(df["date"], month)]
    models = [c[len("pred_"):] for c in df.columns if c.startswith("pred_")]

    def docs():
        for r in df.itertuples():
            d = to_date(r.date)
            pred = {m: clean(getattr(r, f"pred_{m}")) for m in models}
            yield {"_id": f"{int(r.zone_id)}_{d:%Y-%m-%d}_h{int(r.horizon)}", "zone_id": int(r.zone_id), "date": d,
                   "horizon": int(r.horizon), "y_true": clean(r.y_true), "pred": {m: v for m, v in pred.items() if v is not None}}
    out = upsert(db.predictions_2025, docs(), log)
    db.predictions_2025.create_index([("horizon", ASCENDING), ("zone_id", ASCENDING), ("date", ASCENDING)], unique=True)
    db.predictions_2025.create_index([("horizon", ASCENDING), ("date", ASCENDING)])
    return out


def load_rows(db, coll_name, df, log, id_cols=None):
    """One document per DataFrame row; _id from id_cols when given, else a stable row index."""
    docs = []
    for i, rec in enumerate(df.to_dict("records")):
        rec = {k: clean(v) for k, v in rec.items()}
        rec["_id"] = "_".join(str(rec[c]) for c in id_cols) if id_cols else i
        docs.append(rec)
    return upsert(db[coll_name], docs, log)


def load_small(db, log):
    m = pd.read_parquet(EXPORT / "metrics.parquet")
    db.metrics.drop()
    load_rows(db, "metrics", m, log)
    db.metrics.create_index([("model", ASCENDING), ("horizon", ASCENDING), ("weather_source", ASCENDING),
                             ("split", ASCENDING), ("group_type", ASCENDING)])
    with open(EXPORT / "bench.json", encoding="utf-8") as f:
        bench = json.load(f)
    db.bench.drop()
    if bench:
        docs = [{"_id": i, **{k: clean(v) for k, v in rec.items()}} for i, rec in enumerate(bench)]
        upsert(db.bench, docs, log)
    cal = pd.read_parquet(EXPORT / "calendar.parquet")
    cal_docs = []
    for rec in cal.to_dict("records"):
        d = to_date(rec["date"])
        rec = {k: clean(v) for k, v in rec.items()}
        rec["date"] = d
        rec["_id"] = f"{d:%Y-%m-%d}"
        cal_docs.append(rec)
    upsert(db.calendar, cal_docs, log)
    with open(EXPORT / "main_model.json", encoding="utf-8") as f:
        mm = json.load(f)
    upsert(db.main_model, [{"_id": "main", **mm}], log)


def write_meta(db, manifest, result):
    db.meta.replace_one({"_id": "load"}, {"_id": "load", "loaded_at": datetime.now(timezone.utc), "export": manifest,
                                          "result": result, "collections": {c: db[c].estimated_document_count() for c in OWNED}}, upsert=True)


def stats(db):
    out = {}
    for c in OWNED:
        try:
            s = db.command("collStats", c)
            out[c] = {"count": s.get("count", 0), "storage_mb": round(s.get("storageSize", 0) / 1e6, 1),
                      "index_mb": round(s.get("totalIndexSize", 0) / 1e6, 1)}
        except Exception:
            out[c] = {"count": 0}
    return out


# --- main --------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify the connection and list the export")
    ap.add_argument("--month", help="load one month of the daily collections, e.g. 2025-01 (small tables always full)")
    ap.add_argument("--all", action="store_true", help="load everything")
    ap.add_argument("--tables", action="store_true", help="reload only the small tables (metrics, bench, calendar, main_model, zones) and meta")
    ap.add_argument("--replace", action="store_true", help="drop the owned collections before loading")
    ap.add_argument("--wipe", action="store_true", help="drop the owned collections and exit")
    args = ap.parse_args()
    log = print

    client = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=5000)
    db = client.get_default_database()
    client.admin.command("ping")
    log(f"connected: db={db.name}")

    if args.wipe:
        for c in OWNED:
            db[c].drop()
        log("dropped: " + ", ".join(OWNED))
        return 0

    files = sorted(EXPORT.glob("*")) if EXPORT.exists() else []
    log(f"export dir {EXPORT}: {len(files)} files")
    for f in files:
        log(f"  {f.name:28s} {f.stat().st_size / 1e6:8.1f} MB")
    manifest = {}
    if (EXPORT / "manifest.json").exists():
        with open(EXPORT / "manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        log("manifest rows: " + json.dumps(manifest.get("rows", {})))
        log("manifest checks ok: " + json.dumps({k: v for k, v in manifest.get("checks", {}).items() if isinstance(v, bool)}))
    if args.check or not (args.month or args.all or args.tables):
        log("current collections: " + json.dumps(stats(db)))
        return 0
    if not manifest:
        log("manifest.json missing: run notebook 09a first", file=sys.stderr)
        return 2

    if args.replace:
        for c in OWNED:
            db[c].drop()
        log("dropped: " + ", ".join(OWNED))

    month = None if args.all else args.month
    t0 = time.time()
    result = {}
    if args.tables:
        result["zones"] = load_zones(db, log)
        load_small(db, log)
        result["seconds"] = round(time.time() - t0, 1)
        result["month"] = "tables"
        write_meta(db, manifest, result)
        log(f"small tables reloaded in {result['seconds']} s: " + json.dumps(stats(db)))
        return 0
    result["zones"] = load_zones(db, log)
    result["counts_15min"] = load_counts(db, log, month)
    result["weather_hourly"] = load_weather(db, log, month)
    result["predictions_2025"] = load_predictions(db, log, month)
    load_small(db, log)
    result["seconds"] = round(time.time() - t0, 1)
    result["month"] = month
    write_meta(db, manifest, result)

    st = stats(db)
    log(f"done in {result['seconds']} s")
    log("collections: " + json.dumps(st, indent=1))
    if args.all:
        exp = manifest.get("rows", {})
        pairs = [("counts_daily", "counts_15min"), ("weather_daily", "weather_hourly"), ("predictions_daily", "predictions_2025"),
                 ("zones", "zones"), ("metrics", "metrics"), ("calendar", "calendar")]
        ok = all(exp.get(a) == st.get(b, {}).get("count") for a, b in pairs)
        log("document counts match the export manifest: " + str(ok))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
