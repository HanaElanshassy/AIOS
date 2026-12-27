#!/usr/bin/env python3
"""Analyze pilot SQLite runs: quality, privacy, PSI-to-fsync alignment, and pre-onset signal lift."""
import argparse
import re
import sqlite3
from pathlib import Path
from statistics import median

PRIVACY_RE = re.compile(r"/home/[^/\s]+|/var/tmp/|aios_bench|--scratch-dir")


def detect_events(psi_vals, enter_pct=10.0, enter_k=3, exit_pct=5.0, exit_m=5):
    """Return list of (t_onset_idx, t_end_idx) with t_onset stamped at the FIRST of the k ticks."""
    events = []
    in_event = False
    above_run = 0
    below_run = 0
    onset_idx = None

    for i, v in enumerate(psi_vals):
        high = (v is not None) and (v >= enter_pct)
        low = (v is not None) and (v < exit_pct)
        if not in_event:
            if high:
                above_run += 1
                if above_run >= enter_k:
                    in_event = True
                    onset_idx = i - enter_k + 1  # FIRST tick of confirmation!
                    below_run = 0
            else:
                above_run = 0
        else:
            if low:
                below_run += 1
                if below_run >= exit_m:
                    events.append((onset_idx, i - exit_m))
                    in_event = False
                    above_run = 0
                    below_run = 0
            else:
                below_run = 0

    if in_event and onset_idx is not None:
        events.append((onset_idx, len(psi_vals) - 1))
    return events


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--glob", default="pilot_*.sqlite3")
    ap.add_argument("--enter-pct", type=float, default=10.0)
    ap.add_argument("--enter-k", type=int, default=3)
    ap.add_argument("--exit-pct", type=float, default=5.0)
    ap.add_argument("--exit-m", type=int, default=5)
    args = ap.parse_args()

    dbs = sorted(args.data_dir.glob(args.glob))
    if not dbs:
        raise SystemExit(f"No files matching {args.glob} in {args.data_dir}")

    print("=== 1. PILOT RUN QUALITY & PRIVACY SUMMARY ===")
    quiet_signals = {k: [] for k in (
        "dirty_bytes", "writeback_bytes", "write_bytes_s", "read_bytes_s",
        "busy_ms_s", "disk_inflight", "iowait_pct", "procs_blocked", "psi_io_some_avg10",
    )}
    pre_onset_signals = {k: [] for k in quiet_signals}
    all_runs = []

    for db_path in dbs:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        meta = conn.execute("SELECT * FROM run_meta LIMIT 1").fetchone()
        rows = conn.execute("SELECT * FROM samples ORDER BY seq_no").fetchall()
        probes = conn.execute("SELECT * FROM sync_probe WHERE status='OK' ORDER BY mono_ns").fetchall()

        n = len(rows)
        n_ok = sum(1 for r in rows if r["quality_overall"] == "OK")
        n_gap = sum(1 for r in rows if r["quality_overall"] == "GAP")
        n_rst = sum(1 for r in rows if r["quality_overall"] == "RESET")

        # Privacy check on stored JSON frames
        priv_hits = sum(1 for r in rows if PRIVACY_RE.search(r["frame_json"] or ""))

        psi_series = [r["psi_io_some_pct_1s"] for r in rows]
        events = detect_events(psi_series, args.enter_pct, args.enter_k, args.exit_pct, args.exit_m)
        probe_ms = [p["sync_latency_ms"] for p in probes if p["sync_latency_ms"] is not None]

        # Match probe latencies inside detected events vs outside events
        in_ev_ms, out_ev_ms = [], []
        ev_spans = [(rows[a]["mono_ns"], rows[b]["mono_ns"]) for a, b in events]
        for p in probes:
            if p["sync_latency_ms"] is None:
                continue
            inside = any(a <= p["mono_ns"] <= b for a, b in ev_spans)
            (in_ev_ms if inside else out_ev_ms).append(p["sync_latency_ms"])

        print(
            f"  {meta['run_id']:20s} [{meta['category']:14s}] n={n:4d} ok={n_ok:4d} "
            f"gap={n_gap:2d} rst={n_rst:2d} priv_hits={priv_hits} | "
            f"events={len(events):2d} | max_psi1s={max((x for x in psi_series if x is not None), default=0):5.1f}% | "
            f"sync_ms p50={pct(probe_ms, 0.5) or 0:6.1f} p95={pct(probe_ms, 0.95) or 0:7.1f} "
            f"in_ev_p50={pct(in_ev_ms, 0.5) or 0:7.1f}"
        )
        print(f"     os={meta['os_release']} | kernel={meta['kernel_release']} | dev={meta['target_dev_key']} | sched={meta['scheduler']}")

        if meta["category"] == "quiet":
            for r in rows:
                if r["quality_overall"] == "OK":
                    for k in quiet_signals:
                        if r[k] is not None:
                            quiet_signals[k].append(r[k])

        for onset_i, _ in events:
            for j in range(max(0, onset_i - 10), onset_i):
                if rows[j]["quality_overall"] == "OK":
                    for k in pre_onset_signals:
                        if rows[j][k] is not None:
                            pre_onset_signals[k].append(rows[j][k])

        all_runs.append((meta["run_id"], meta["category"], psi_series))
        conn.close()

    print("\n=== 2. THRESHOLD SENSITIVITY (EVENT COUNTS) ===")
    for tau in (5.0, 10.0, 15.0):
        for k in (2, 3):
            counts = {rid: len(detect_events(s, tau, k, tau / 2.0, 5)) for rid, _, s in all_runs}
            print(f"  enter>={tau:4.1f}% for {k}s: {counts}")

    print("\n=== 3. PRE-ONSET SIGNAL CHECK ([t_onset-10s .. t_onset-1s] vs QUIET MEDIAN) ===")
    for k in quiet_signals:
        qm = median(quiet_signals[k]) if quiet_signals[k] else None
        pm = median(pre_onset_signals[k]) if pre_onset_signals[k] else None
        p90 = pct(pre_onset_signals[k], 0.90) if pre_onset_signals[k] else None
        print(f"  {k:20s}: quiet_p50={qm if qm is not None else 'N/A'!s:>12} | "
              f"pre_onset_p50={pm if pm is not None else 'N/A'!s:>12} | "
              f"pre_onset_p90={p90 if p90 is not None else 'N/A'!s:>12}")


if __name__ == "__main__":
    main()
