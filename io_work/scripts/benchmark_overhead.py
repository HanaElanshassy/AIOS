#!/usr/bin/env python3
"""Measure p50/p95 inference latency (ms), CPU %, and RSS (MiB) for DiskIOInferenceAdapter (NFR3)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_work.src.adapter import DiskIOInferenceAdapter
from io_work.src.pipeline import load_runs_from_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=500)
    args = ap.parse_args()

    adapter = DiskIOInferenceAdapter(args.artifact)
    runs = load_runs_from_dir(args.data_dir)
    if not runs:
        raise SystemExit(f"No SQLite runs in {args.data_dir}")
    _, df = runs[0]
    win = df.iloc[20 : 20 + adapter.window_s].copy()

    proc = psutil.Process(os.getpid())
    latencies_ms = []
    t_wall0 = time.perf_counter()
    t_cpu0 = proc.cpu_times()

    for _ in range(args.iters):
        now_ns = int(win["mono_ns"].iloc[-1]) + 100_000_000
        t0 = time.perf_counter_ns()
        _ = adapter.predict(win, now_mono_ns=now_ns)
        latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

    t_cpu1 = proc.cpu_times()
    wall_s = time.perf_counter() - t_wall0
    cpu_s = (t_cpu1.user - t_cpu0.user) + (t_cpu1.system - t_cpu0.system)
    rss_mib = proc.memory_info().rss / (1024 * 1024)

    report = {
        "model_version": adapter.model_name,
        "iters": args.iters,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "latency_max_ms": round(float(np.max(latencies_ms)), 3),
        "cpu_time_per_call_ms": round(1000.0 * cpu_s / args.iters, 3),
        "approx_cpu_pct_at_1hz": round(100.0 * (cpu_s / args.iters), 3),
        "rss_mib": round(rss_mib, 2),
        "wall_s": round(wall_s, 3),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
