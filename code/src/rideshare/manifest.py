"""Per-stage, per-month completion records so every notebook can resume.

manifests/<stage>.json  ->  {"2025-01": {"status": "ok", "stats": {...}, "seconds": 123.4,
                                          "runtime": {...}, "finished_at": "..."}, ...}
"""
import json
import os
import platform
import time
from datetime import datetime, timezone

from .config import DRIVE_ROOT


def _path(stage):
    os.makedirs(os.path.join(DRIVE_ROOT, "manifests"), exist_ok=True)
    return os.path.join(DRIVE_ROOT, "manifests", f"{stage}.json")


def load(stage):
    p = _path(stage)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save(stage, data):
    p = _path(stage)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def done(stage, key, output_dir=None):
    """True when the manifest says ok AND (if given) the output dir has _SUCCESS."""
    rec = load(stage).get(key)
    if not rec or rec.get("status") != "ok":
        return False
    if output_dir is not None and not os.path.exists(os.path.join(output_dir, "_SUCCESS")):
        return False
    return True


def mark(stage, key, stats, seconds, status="ok", runtime=None):
    data = load(stage)
    data[key] = {
        "status": status,
        "stats": stats,
        "seconds": round(seconds, 2),
        "runtime": runtime or describe_runtime(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save(stage, data)
    return data[key]


def describe_runtime():
    info = {"python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_gb"] = round(vm.total / 2 ** 30, 1)
        info["high_ram"] = vm.total > 20 * 2 ** 30
        du = psutil.disk_usage("/content")
        info["disk_free_gb"] = round(du.free / 2 ** 30, 1)
    except Exception:
        pass
    return info


class Timer:
    """with Timer() as t: ...; t.seconds"""

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0
        return False
