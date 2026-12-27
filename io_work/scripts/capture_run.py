#!/usr/bin/env python3
"""1-second non-root Disk I/O capture wrapper around gp1_demo.telemetry.Collector."""
import argparse
import json
import os
import shutil
import signal
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gp1_demo.telemetry import Collector, capabilities

STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def resolve_whole_disk(path: Path):
    """Return (maj:min, scheduler_str) for the whole disk backing path, without storing paths."""
    try:
        st = os.stat(path)
        maj, minor = os.major(st.st_dev), os.minor(st.st_dev)
        node = Path(f"/sys/dev/block/{maj}:{minor}").resolve()
        for _ in range(4):
            slaves = node / "slaves"
            if slaves.is_dir():
                children = sorted(slaves.iterdir())
                if children:
                    node = children[0].resolve()
                    continue
            break
        if (node / "partition").exists():
            node = node.parent
        dev_key = (node / "dev").read_text().strip()
        sched_p = node / "queue" / "scheduler"
        sched = sched_p.read_text().strip() if sched_p.exists() else "unavailable"
        return dev_key, sched
    except OSError:
        return None, "unavailable"


def init_db(db_path: Path):
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS run_meta (
            run_id TEXT PRIMARY KEY,
            host_alias TEXT NOT NULL,
            category TEXT NOT NULL,
            workload_label TEXT NOT NULL,
            split_tag TEXT,
            os_release TEXT,
            kernel_release TEXT,
            target_dev_key TEXT,
            scheduler TEXT,
            interval_s REAL NOT NULL,
            sync_probe_enabled INTEGER NOT NULL,
            start_utc TEXT NOT NULL,
            end_utc TEXT
        );
        CREATE TABLE IF NOT EXISTS samples (
            run_id TEXT NOT NULL,
            seq_no INTEGER NOT NULL,
            utc TEXT NOT NULL,
            mono_ns INTEGER NOT NULL,
            dt_s REAL,
            quality_overall TEXT NOT NULL,
            invalid_reason TEXT,
            psi_io_some_avg10 REAL,
            psi_io_some_avg60 REAL,
            psi_io_full_avg10 REAL,
            psi_io_some_pct_1s REAL,
            psi_io_full_pct_1s REAL,
            psi_cpu_some_pct_1s REAL,
            psi_mem_some_pct_1s REAL,
            dirty_bytes INTEGER,
            writeback_bytes INTEGER,
            mem_available_bytes INTEGER,
            cpu_pct REAL,
            iowait_pct REAL,
            procs_running INTEGER,
            procs_blocked INTEGER,
            read_bytes_s REAL,
            write_bytes_s REAL,
            read_ios_s REAL,
            write_ios_s REAL,
            busy_ms_s REAL,
            weighted_io_ms_s REAL,
            disk_inflight INTEGER,
            top_io_pid INTEGER,
            top_io_start_ticks INTEGER,
            top_io_bytes_s REAL,
            frame_json TEXT NOT NULL,
            PRIMARY KEY (run_id, seq_no)
        );
        CREATE INDEX IF NOT EXISTS idx_samples_mono ON samples(run_id, mono_ns);
        CREATE TABLE IF NOT EXISTS sync_probe (
            run_id TEXT NOT NULL,
            probe_seq INTEGER NOT NULL,
            utc TEXT NOT NULL,
            mono_ns INTEGER NOT NULL,
            block_bytes INTEGER NOT NULL,
            sync_latency_ms REAL,
            status TEXT NOT NULL,
            error_code TEXT,
            PRIMARY KEY (run_id, probe_seq)
        );
        """
    )
    conn.commit()
    return conn


def aggregate_disks(disk_dict, target_dev_key):
    if not disk_dict:
        return None
    if target_dev_key and target_dev_key in disk_dict:
        return disk_dict[target_dev_key]
    valid = [v for v in disk_dict.values() if isinstance(v, dict)]
    if not valid:
        return None
    keys = set().union(*(v.keys() for v in valid))
    return {k: sum(v[k] for v in valid if k in v and v[k] is not None) for k in keys}


def extract_row(run_id, seq_no, frame, dt_s, max_gap_s, target_dev_key):
    q = frame.get("quality", {})
    host = frame.get("host", {})
    reasons = []

    if dt_s is None:
        timing_state = "WARMING_UP"
        reasons.append("warmup")
    elif dt_s <= 0:
        timing_state = "STALE"
        reasons.append("non_monotonic")
    elif dt_s > max_gap_s:
        timing_state = "GAP"
        reasons.append(f"gap_{dt_s:.2f}s")
    else:
        timing_state = "OK"

    bad_timing = timing_state != "OK"
    reset_keys = [k for k, v in q.items() if v in ("reset", "reset_or_no_ticks")]
    missing_core = [k for k in ("psi.io", "disks", "memory") if k in q]
    if reset_keys:
        reasons.extend(f"reset:{k}" for k in reset_keys)
    if missing_core:
        reasons.extend(f"{k}:{q[k]}" for k in missing_core)

    if bad_timing:
        quality_overall = timing_state
    elif reset_keys:
        quality_overall = "RESET"
    elif missing_core:
        quality_overall = "DEGRADED"
    else:
        quality_overall = "OK"

    psi_io = (host.get("psi") or {}).get("io") or {}
    psi_rates = host.get("psi_rates") or {}
    io_pr = None if bad_timing else psi_rates.get("io")
    cpu_pr = None if bad_timing else psi_rates.get("cpu")
    mem_pr = None if bad_timing else psi_rates.get("memory")

    psi_io_some_pct_1s = (io_pr["some_us_s"] / 10_000.0) if (io_pr and "some_us_s" in io_pr) else None
    psi_io_full_pct_1s = (io_pr["full_us_s"] / 10_000.0) if (io_pr and "full_us_s" in io_pr) else None
    psi_cpu_some_pct_1s = (cpu_pr["some_us_s"] / 10_000.0) if (cpu_pr and "some_us_s" in cpu_pr) else None
    psi_mem_some_pct_1s = (mem_pr["some_us_s"] / 10_000.0) if (mem_pr and "some_us_s" in mem_pr) else None

    mem = host.get("memory_bytes") or {}
    dr = None if bad_timing else aggregate_disks(host.get("disk_rates") or {}, target_dev_key)
    infl = host.get("disk_inflight") or {}
    if target_dev_key and target_dev_key in infl:
        inflight_val = infl[target_dev_key]
    elif infl:
        inflight_val = sum(infl.values())
    else:
        inflight_val = None

    top_pid = top_start = top_bps = None
    procs = frame.get("processes") or []
    if procs and not bad_timing:
        p0 = procs[0]
        if p0.get("io_rates"):
            top_pid = p0["pid"]
            top_start = p0["start_ticks"]
            top_bps = p0["io_rates"]["read_bytes_s"] + p0["io_rates"]["write_bytes_s"]

    return (
        run_id,
        seq_no,
        frame["utc"],
        frame["mono_ns"],
        dt_s,
        quality_overall,
        ",".join(reasons) if reasons else None,
        (psi_io.get("some") or {}).get("avg10_pct"),
        (psi_io.get("some") or {}).get("avg60_pct"),
        (psi_io.get("full") or {}).get("avg10_pct"),
        psi_io_some_pct_1s,
        psi_io_full_pct_1s,
        psi_cpu_some_pct_1s,
        psi_mem_some_pct_1s,
        mem.get("Dirty"),
        mem.get("Writeback"),
        mem.get("MemAvailable"),
        None if bad_timing else (host.get("cpu_pct") or {}).get("cpu"),
        None if bad_timing else (host.get("iowait_pct") or {}).get("cpu"),
        host.get("procs_running"),
        host.get("procs_blocked"),
        dr.get("read_bytes_s") if dr else None,
        dr.get("write_bytes_s") if dr else None,
        dr.get("read_ios_s") if dr else None,
        dr.get("write_ios_s") if dr else None,
        dr.get("busy_ms_s") if dr else None,
        dr.get("weighted_io_ms_s") if dr else None,
        inflight_val,
        top_pid,
        top_start,
        top_bps,
        json.dumps(frame, separators=(",", ":"), allow_nan=False),
    )


def merge_probe_jsonl(conn, run_id: str, probe_jsonl: Path):
    if not probe_jsonl or not probe_jsonl.exists():
        return
    rows = []
    for line in probe_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append(
            (
                run_id,
                r["probe_seq"],
                r["utc"],
                r["mono_ns"],
                r["block_bytes"],
                r["sync_latency_ms"],
                r["status"],
                r["error_code"],
            )
        )
    if rows:
        conn.executemany(
            """INSERT OR REPLACE INTO sync_probe
               (run_id, probe_seq, utc, mono_ns, block_bytes, sync_latency_ms, status, error_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-db", required=True, type=Path)
    ap.add_argument(
        "--category",
        required=True,
        choices=["quiet", "ramp", "stepped_direct", "spike", "mixed", "confounder"],
    )
    ap.add_argument("--workload-label", required=True)
    ap.add_argument("--split-tag", default="pilot")
    ap.add_argument("--host-alias", default="host-01")
    ap.add_argument("--scratch-dir", type=Path, default=Path.home() / "aios_bench")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-gap-s", type=float, default=2.5)
    ap.add_argument("--duration", type=float, default=0.0, help="0 = run until SIGTERM/SIGINT")
    ap.add_argument("--proc-limit", type=int, default=16)
    ap.add_argument("--probe-jsonl", type=Path, default=None)
    ap.add_argument("--no-ram-buffer", action="store_true")
    args = ap.parse_args()

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SystemExit("Refusing to run as root (matches gp1_demo unprivileged guard).")

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    args.out_db.parent.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    use_shm = (not args.no_ram_buffer) and Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK)
    work_db = Path(f"/dev/shm/aios_cap_{args.run_id}_{os.getpid()}.sqlite3") if use_shm else args.out_db

    dev_key, scheduler = resolve_whole_disk(args.scratch_dir)
    caps = capabilities()
    conn = init_db(work_db)
    conn.execute(
        """INSERT OR REPLACE INTO run_meta
           (run_id, host_alias, category, workload_label, split_tag, os_release, kernel_release,
            target_dev_key, scheduler, interval_s, sync_probe_enabled, start_utc)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            args.run_id, args.host_alias, args.category, args.workload_label, args.split_tag,
            caps.get("os"), caps.get("kernel"), dev_key, scheduler, args.interval,
            1 if args.probe_jsonl else 0, utc_now(),
        ),
    )
    conn.commit()

    collector = Collector(pids=(), limit=args.proc_limit)
    interval_ns = int(args.interval * 1e9)
    start_ns = time.monotonic_ns()
    next_tick_ns = start_ns
    prev_mono_ns = None
    seq_no = 0
    pending = []

    try:
        while not STOP:
            now_ns = time.monotonic_ns()
            if args.duration > 0 and (now_ns - start_ns) >= int(args.duration * 1e9):
                break
            if now_ns < next_tick_ns:
                time.sleep(min(0.25, (next_tick_ns - now_ns) / 1e9))
                continue

            frame = collector.sample()
            seq_no += 1
            dt_s = None if prev_mono_ns is None else (frame["mono_ns"] - prev_mono_ns) / 1e9
            pending.append(extract_row(args.run_id, seq_no, frame, dt_s, args.max_gap_s, dev_key))
            prev_mono_ns = frame["mono_ns"]

            if len(pending) >= 10:
                conn.executemany(
                    "INSERT INTO samples VALUES (" + ",".join(["?"] * 32) + ")",
                    pending,
                )
                conn.commit()
                pending.clear()

            next_tick_ns += interval_ns
            if next_tick_ns < time.monotonic_ns():
                next_tick_ns = time.monotonic_ns() + interval_ns
    finally:
        if pending:
            conn.executemany("INSERT INTO samples VALUES (" + ",".join(["?"] * 32) + ")", pending)
            conn.commit()
        merge_probe_jsonl(conn, args.run_id, args.probe_jsonl)
        conn.execute("UPDATE run_meta SET end_utc = ? WHERE run_id = ?", (utc_now(), args.run_id))
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
        if use_shm and work_db.exists():
            shutil.copy2(work_db, args.out_db)
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(work_db) + suffix)
                if p.exists():
                    p.unlink()
        if args.probe_jsonl and args.probe_jsonl.exists():
            args.probe_jsonl.unlink()


if __name__ == "__main__":
    main()
