"""Stage 7: scalability experiments A-F (plan section 9, BigData_Evidence_Guide section 1).

Every measured step is one row in bench/<experiment>.csv:
    experiment, setting, months, phase, run, seconds, bytes_in, bytes_out, rows_out,
    peak_rss_mb, peak_machine_used_mb, memory_basis, status, note, runtime, finished_at
peak_rss_mb is the peak resident memory of the process that does the work (the pandas child
process for B, the Spark JVM for Spark jobs), sampled every 0.2 s; peak_machine_used_mb is
the whole VM (total - available). A row already in the CSV is skipped, so a restarted
notebook resumes where it stopped. Network download / Drive copy time is its own phase and
never part of a Spark timing.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import pandas as pd
import psutil
from pyspark.sql import functions as F

from . import evaluate as ev
from .config import BK_ZONES, DRIVE_ROOT, MONTHS, PLATFORMS, WORK
from .ingest import raw_drive
from .manifest import describe_runtime
from .timeutil import bin_start_col

BENCH_COLS = ["experiment", "setting", "months", "phase", "run", "seconds", "bytes_in", "bytes_out", "rows_out",
              "peak_rss_mb", "peak_machine_used_mb", "memory_basis", "status", "note", "runtime", "finished_at"]
TRIP_COLS = {"hvfhs_license_num": "string", "PULocationID": "int", "pickup_datetime": "timestamp"}
B_FILE = "2025-01"                       # plan 9 B / D: the month already reconciled with the proposal
C_MONTHS = (1, 3, 6, 12, 24)             # first n months of config.MONTHS
C_REPEATS = {1: 2, 3: 2, 6: 2, 12: 1, 24: 1}   # 2 runs (median) where cheap; 1 run for the long ones, recorded
F_MONTHS = 3
F_SHUFFLE = (4, 16, 64)


# --- paths ---------------------------------------------------------------------
def bench_path(experiment, trial=False):
    return os.path.join(ev.out_dir("bench", trial), f"{experiment}.csv")


def raw_work(ym):
    return os.path.join(WORK, "bench", "raw", f"fhvhv_tripdata_{ym}.parquet")


def work_dir(*parts):
    d = os.path.join(WORK, "bench", *parts)
    os.makedirs(d, exist_ok=True)
    return d


def dir_bytes(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
               if not f.startswith((".", "_")))


# --- memory sampling -------------------------------------------------------------
def spark_jvm(spark):
    """psutil.Process of the Spark driver JVM (local mode: everything runs in it)."""
    try:
        pid = spark.sparkContext._jvm.java.lang.ProcessHandle.current().pid()
        return psutil.Process(int(pid))
    except Exception:
        kids = [p for p in psutil.Process().children(recursive=True) if "java" in p.name().lower()]
        return kids[0] if kids else None


class MemorySampler:
    """Background thread: peak RSS of one process and peak machine-wide used memory."""

    def __init__(self, proc=None, interval=0.2, guard_mb=None, on_guard=None):
        self.proc, self.interval, self.guard_mb, self.on_guard = proc, interval, guard_mb, on_guard
        self.peak_rss = 0
        self.peak_used = 0
        self.guard_hit = False
        self._stop = threading.Event()

    def _sample(self):
        vm = psutil.virtual_memory()
        self.peak_used = max(self.peak_used, vm.total - vm.available)
        if self.proc is not None:
            try:
                self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
            except psutil.Error:
                pass
        if self.guard_mb is not None and vm.available < self.guard_mb * 2 ** 20 and not self.guard_hit:
            self.guard_hit = True
            if self.on_guard:
                self.on_guard()

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._sample()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self._sample()
        return False


# --- the CSV log -------------------------------------------------------------------
def load(experiment, trial=False):
    p = bench_path(experiment, trial)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=BENCH_COLS)


def is_done(experiment, setting, months, phase, run, trial=False):
    b = load(experiment, trial)
    if b.empty:
        return False
    return ((b["setting"].astype(str) == str(setting)) & (b["months"] == months) & (b["phase"] == phase)
            & (b["run"] == run) & (b["status"] == "ok")).any()


def record(experiment, row, trial=False):
    row = {c: row.get(c) for c in BENCH_COLS}
    row["experiment"] = experiment
    row["runtime"] = json.dumps(describe_runtime())
    row["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    p = bench_path(experiment, trial)
    pd.DataFrame([row]).to_csv(p, mode="a", header=not os.path.exists(p), index=False)
    return row


def measure(experiment, setting, months, phase, fn, run=1, proc=None, basis="", trial=False, log=print, force=False):
    """Run fn() once under a timer and memory sampler and log one row; fn returns a dict of extra columns.
    Skipped when the same (setting, months, phase, run) is already logged as ok, unless force=True
    (copies to local disk: a new VM has an empty disk even though the copy was logged before)."""
    if not force and is_done(experiment, setting, months, phase, run, trial):
        log(f"  skip {experiment} {setting} months={months} {phase} run{run} (done)")
        return None
    with MemorySampler(proc) as ms:
        t0 = time.time()
        extra = fn() or {}
        sec = time.time() - t0
    row = {"setting": setting, "months": months, "phase": phase, "run": run, "seconds": round(sec, 2),
           "peak_rss_mb": round(ms.peak_rss / 2 ** 20) if proc is not None else None,
           "peak_machine_used_mb": round(ms.peak_used / 2 ** 20), "memory_basis": basis, "status": "ok", **extra}
    record(experiment, row, trial)
    log(f"  {experiment} {setting} months={months} {phase} run{run}: {sec:.1f}s"
        + (f", peak RSS {row['peak_rss_mb']} MB" if row["peak_rss_mb"] else "")
        + (f", out {extra['bytes_out'] / 1e6:.1f} MB" if extra.get("bytes_out") else ""))
    return row


def table(experiment, trial=False):
    """Median seconds per (setting, months, phase) with the number of runs."""
    b = load(experiment, trial)
    b = b[b["status"] == "ok"]
    if b.empty:
        return b
    return (b.groupby(["setting", "months", "phase"], sort=False)
             .agg(runs=("run", "nunique"), seconds_median=("seconds", "median"), seconds_min=("seconds", "min"),
                  seconds_max=("seconds", "max"), bytes_in=("bytes_in", "max"), bytes_out=("bytes_out", "max"),
                  rows_out=("rows_out", "max"),
                  peak_rss_mb=("peak_rss_mb", "max"), peak_machine_used_mb=("peak_machine_used_mb", "max")))


# --- A: full-processing record from manifests/clean.json ---------------------------------
def experiment_a(clean_manifest, trial=False):
    """Stage 2 per-month record (rows, phase seconds, sizes) as bench/A_ingest.csv; no compute."""
    rows = []
    for ym, rec in sorted(clean_manifest.items()):
        s = rec.get("stats", {})
        rows.append({"month": ym, "status": rec.get("status"), "rows_in_file": s.get("rows_in_file"),
                     "rows_brooklyn": s.get("rows_brooklyn"), "rows_final": s.get("rows_final"),
                     "raw_bytes": s.get("raw_bytes"), "clean_bytes": s.get("clean_bytes"),
                     "source": s.get("source"), "seconds_fetch": s.get("seconds_fetch"),
                     "seconds_stats": s.get("seconds_stats"), "seconds_write": s.get("seconds_write"),
                     "seconds_dedup_copy": s.get("seconds_dedup_copy"), "seconds_total": rec.get("seconds"),
                     "runtime": json.dumps(rec.get("runtime", {}))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ev.out_dir("bench", trial), "A_ingest.csv"), index=False)
    return df


# --- copies to the VM's local disk ---------------------------------------------------
def stage_raw(months, trial=False, log=print):
    """Copy raw/ monthly files from Drive to local disk (phase copy, logged under experiment 'copy')."""
    for ym in months:
        dst = raw_work(ym)
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(raw_drive(ym)):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        def go():
            shutil.copyfile(raw_drive(ym), dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            return {"bytes_in": os.path.getsize(dst)}
        measure("copy", "raw_drive_to_local", 1, f"copy_{ym}", go, trial=trial, log=log, force=True)
    return [raw_work(ym) for ym in months]


def stage_clean(months=None, trial=False, log=print):
    """Copy clean/year=YYYY/month=MM from Drive to local disk once (all 24 months unless a list is given)."""
    dst = os.path.join(WORK, "bench", "clean")
    for ym in months or MONTHS:
        part = os.path.join(f"year={ym[:4]}", f"month={ym[5:7]}")
        if os.path.exists(os.path.join(dst, part, "_SUCCESS")):
            continue

        def go():
            target = os.path.join(dst, part)
            shutil.rmtree(target, ignore_errors=True)
            shutil.rmtree(target + ".tmp", ignore_errors=True)
            shutil.copytree(os.path.join(DRIVE_ROOT, "clean", part), target + ".tmp")
            os.replace(target + ".tmp", target)         # an interrupted copy never looks complete
            return {"bytes_in": dir_bytes(target)}
        measure("copy", "clean_drive_to_local", 1, f"copy_{ym}", go, trial=trial, log=log, force=True)
    return dst


def make_sample(src, dst, rows=1_000_000):
    """TRIAL only: the first `rows` rows of a monthly file, so the flow can be checked in minutes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if not os.path.exists(dst):
        batch = next(pq.ParquetFile(src).iter_batches(batch_size=rows))
        pq.write_table(pa.Table.from_batches([batch]), dst)
    return dst


# --- the shared Spark job: filter Brooklyn Uber/Lyft and count per zone x 15 min ---------------
def read_trips(spark, paths, columns=TRIP_COLS):
    """One DataFrame over several monthly files; each file is read and cast on its own so months
    whose physical types differ still union (the same reason 01 casts every column)."""
    dfs = [spark.read.parquet(p).select(*[F.col(c).cast(t).alias(c) for c, t in columns.items()]) for p in paths]
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d)
    return out


def brooklyn_counts(trips):
    c = F.col("hvfhs_license_num").isin(list(PLATFORMS)) & F.col("PULocationID").isin(BK_ZONES)
    return (trips.filter(c)
                 .groupBy(F.col("PULocationID").alias("zone_id"), bin_start_col().alias("bin_start"))
                 .agg(F.count("*").alias("n_total")))


def scale_job(spark, paths, out):
    """Experiment C / F job: read -> filter -> aggregate to zone x 15 min -> write Parquet."""
    shutil.rmtree(out, ignore_errors=True)
    brooklyn_counts(read_trips(spark, paths)).write.mode("overwrite").parquet(out)
    return {"bytes_in": sum(os.path.getsize(p) for p in paths), "bytes_out": dir_bytes(out)}


# --- B: single-machine memory, same file three ways --------------------------------------
_CHILD = r'''
import sys, time, json
path, how = sys.argv[1], sys.argv[2]
t0 = time.time()
if how == "pandas_all_columns":
    import pandas as pd
    df = pd.read_parquet(path)
elif how == "pyarrow_3_columns":
    import pyarrow.parquet as pq
    df = pq.read_table(path, columns=["hvfhs_license_num", "PULocationID", "pickup_datetime"]).to_pandas()
else:
    raise SystemExit("unknown " + how)
print(json.dumps({"rows": len(df), "columns": df.shape[1], "seconds_read": round(time.time() - t0, 2),
                  "frame_mb": round(df.memory_usage(deep=True).sum() / 2 ** 20)}), flush=True)
'''

GUARD_MB = 600     # stop a pandas child when the VM has less than this left, before the kernel itself dies


def b_child(path, how):
    """Read the file in a separate Python process; returns the measured row. If the VM runs out of
    memory the child is stopped (guard) or killed by the OS, and the notebook kernel survives."""
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, path, how], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    p = psutil.Process(proc.pid)
    avail0 = round(psutil.virtual_memory().available / 2 ** 20)
    with MemorySampler(p, guard_mb=GUARD_MB, on_guard=proc.kill) as ms:
        t0 = time.time()
        out, err = proc.communicate()
        sec = time.time() - t0
    info = {}
    for line in out.splitlines():
        if line.startswith("{"):
            info = json.loads(line)
    if proc.returncode == 0:
        status, note = "ok", json.dumps(info)
    elif ms.guard_hit:
        status, note = "out_of_memory", f"stopped by guard: VM had < {GUARD_MB} MB available"
    elif proc.returncode in (-9, 137):
        status, note = "out_of_memory", "killed by the OS (SIGKILL), most likely the OOM killer"
    else:
        status, note = "error", (err or "")[-400:]
    note = f"VM available at start {avail0} MB | " + note
    return {"seconds": round(sec, 2), "peak_rss_mb": round(ms.peak_rss / 2 ** 20),
            "peak_machine_used_mb": round(ms.peak_used / 2 ** 20), "memory_basis": "child process RSS",
            "status": status, "note": note, "rows_out": info.get("rows"), "bytes_in": os.path.getsize(path)}


def experiment_b(spark, path, ym=B_FILE, runs=1, trial=False, log=print):
    for how in ("pandas_all_columns", "pyarrow_3_columns"):
        for r in range(1, runs + 1):
            b = load("B_memory", trial)
            if not b.empty and ((b["setting"] == how) & (b["run"] == r)).any():
                log(f"  skip B {how} run{r} (logged)")      # an out_of_memory row is a result, not retried
                continue
            row = b_child(path, how)
            record("B_memory", {"setting": how, "months": 1, "phase": f"read_{ym}", "run": r, **row}, trial)
            log(f"  B {how} run{r}: {row['status']} {row['seconds']}s, peak RSS {row['peak_rss_mb']} MB, "
                f"VM used peak {row['peak_machine_used_mb']} MB | {row['note'][:120]}")
    out = work_dir("B_spark_out")
    for r in range(1, runs + 1):
        measure("B_memory", "spark_filter_aggregate_write", 1, f"read_{ym}", lambda: scale_job(spark, [path], out),
                run=r, proc=spark_jvm(spark), basis="Spark JVM RSS (driver memory cap 8g)", trial=trial, log=log)


# --- C: data-size curve ---------------------------------------------------------------
def experiment_c(spark, months_list=C_MONTHS, repeats=C_REPEATS, trial=False, log=print):
    jvm = spark_jvm(spark)
    for n in months_list:
        paths = [raw_work(ym) for ym in MONTHS[:n]]
        out = work_dir("C_out", f"m{n}")
        for r in range(1, repeats.get(n, 1) + 1):
            measure("C_scale", "filter_aggregate_write", n, "spark_job", lambda: scale_job(spark, paths, out),
                    run=r, proc=jvm, basis="Spark JVM RSS", trial=trial, log=log)


# --- D: file format and column projection ------------------------------------------------
def experiment_d(spark, raw_path, clean_month_dir, runs=2, trial=False, log=print):
    """Parquet vs CSV of the same Brooklyn month; 5 columns vs all columns of the raw file."""
    jvm = spark_jvm(spark)
    pq_df = spark.read.parquet(clean_month_dir)
    csv_dir = os.path.join(WORK, "bench", "D_csv")

    def write_csv():
        pq_df.write.mode("overwrite").option("header", True).csv(csv_dir)
        return {"bytes_in": dir_bytes(clean_month_dir), "bytes_out": dir_bytes(csv_dir)}
    missing = not os.path.exists(os.path.join(csv_dir, "_SUCCESS"))      # new VM, or a TRIAL copy from the same VM
    if missing or not is_done("D_format", "write_csv_copy", 1, "write", 1, trial):
        measure("D_format", "write_csv_copy", 1, "write", write_csv, proc=jvm, basis="Spark JVM RSS",
                trial=trial, log=log, force=missing)
    sizes = {"parquet": dir_bytes(clean_month_dir), "csv": dir_bytes(csv_dir)}
    query = (F.col("PULocationID") == 61) & (F.col("trip_miles") > 2)

    def q(fmt):
        df = spark.read.parquet(clean_month_dir) if fmt == "parquet" else \
            spark.read.schema(pq_df.schema).option("header", True).csv(csv_dir)
        n = df.filter(query).count()
        return {"bytes_in": sizes[fmt], "rows_out": n}

    def proj(cols):
        df = spark.read.parquet(raw_path)
        df.select(*(cols or df.columns)).write.format("noop").mode("overwrite").save()
        return {"bytes_in": os.path.getsize(raw_path), "rows_out": len(cols or df.columns)}

    five = ["hvfhs_license_num", "PULocationID", "DOLocationID", "pickup_datetime", "trip_miles"]
    for r in range(1, runs + 1):
        for fmt in ("parquet", "csv"):
            measure("D_format", f"filter_count_{fmt}", 1, "query", lambda: q(fmt), run=r, proc=jvm,
                    basis="Spark JVM RSS", trial=trial, log=log)
        for label, cols in (("raw_5_columns", five), ("raw_all_columns", None)):
            measure("D_format", label, 1, "scan_noop", lambda: proj(cols), run=r, proc=jvm,
                    basis="Spark JVM RSS", trial=trial, log=log)
    return sizes


# --- E: partition pruning on clean/ ---------------------------------------------------
def experiment_e(spark, clean_dir, ym=B_FILE, runs=2, trial=False, log=print):
    jvm = spark_jvm(spark)
    y, m = int(ym[:4]), int(ym[5:7])
    lo, hi = f"{ym}-01 00:00:00", f"{y + (m == 12)}-{m % 12 + 1:02d}-01 00:00:00"
    month_dir = os.path.join(clean_dir, f"year={y}", f"month={m:02d}")

    def files(path):
        return sum(1 for d, _, fs in os.walk(path) for f in fs if f.endswith(".parquet"))

    queries = {
        "partition_filter": lambda: spark.read.parquet(clean_dir).filter((F.col("year") == y) & (F.col("month") == m)),
        "direct_path": lambda: spark.read.parquet(month_dir),
        "timestamp_filter_all_files": lambda: spark.read.parquet(clean_dir).filter(
            (F.col("pickup_datetime") >= F.lit(lo).cast("timestamp")) & (F.col("pickup_datetime") < F.lit(hi).cast("timestamp"))),
    }
    files_listed = {"partition_filter": files(month_dir), "direct_path": files(month_dir),
                    "timestamp_filter_all_files": files(clean_dir)}
    for r in range(1, runs + 1):
        for name, make in queries.items():
            measure("E_partition", name, 1, "count", lambda: {"rows_out": make().count(),
                                                              "note": f"parquet files under the read path that Spark must consider: {files_listed[name]}"},
                    run=r, proc=jvm, basis="Spark JVM RSS", trial=trial, log=log)


# --- F: Spark settings (shuffle partitions, cores) ---------------------------------------------
def f_settings(cpu=None):
    cpu = cpu or os.cpu_count()
    s = [("local[*]", p) for p in F_SHUFFLE]
    cores = [1, 2] + [c for c in (4, 8) if c <= cpu]
    s += [(f"local[{c}]", 16) for c in cores if f"local[{c}]" != f"local[{cpu}]"]
    return s


def experiment_f(get_spark, months=F_MONTHS, runs=2, trial=False, log=print):
    """Each setting gets a fresh SparkSession (stop + rebuild), otherwise master / partitions do not change."""
    from pyspark.sql import SparkSession
    paths = [raw_work(ym) for ym in MONTHS[:months]]
    for master, parts in f_settings():
        setting = f"{master}|shuffle={parts}"
        if all(is_done("F_settings", setting, months, "spark_job", r, trial) for r in range(1, runs + 1)):
            log(f"  skip F {setting} (done)")
            continue
        s = SparkSession.getActiveSession()
        if s is not None:
            s.stop()
        spark = get_spark(app_name="bench_F", master=master, shuffle_partitions=parts)
        out = work_dir("F_out")
        for r in range(1, runs + 1):
            measure("F_settings", setting, months, "spark_job", lambda: scale_job(spark, paths, out), run=r,
                    proc=spark_jvm(spark), basis="Spark JVM RSS", trial=trial, log=log)
    s = SparkSession.getActiveSession()
    if s is not None:
        s.stop()
    return get_spark()          # back to the default session for the rest of the notebook
