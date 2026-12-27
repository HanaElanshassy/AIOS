#!/usr/bin/env python3
"""Pilot-only Timed Sync Write probe (turn OFF after pilot calibration)."""
import argparse
import json
import os
import signal
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

STOP = False


def _handle_stop(signum, frame):
    global STOP
    STOP = True


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-dir", required=True, type=Path)
    ap.add_argument("--out-jsonl", required=True, type=Path)
    ap.add_argument("--block-bytes", type=int, default=65536)
    ap.add_argument("--slots", type=int, default=64)  # 4 MiB fixed ring
    ap.add_argument("--interval", type=float, default=1.5)
    ap.add_argument("--duration", type=float, default=0.0)
    args = ap.parse_args()

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SystemExit("Refusing to run as root.")

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    probe_file = args.scratch_dir / f".sync_probe_{os.getpid()}.bin"

    payload = bytearray(os.urandom(args.block_bytes))
    fd = os.open(str(probe_file), os.O_RDWR | os.O_CREAT, 0o600)

    start_ns = time.monotonic_ns()
    next_tick_ns = start_ns
    interval_ns = int(args.interval * 1e9)
    seq = 0

    try:
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            while not STOP:
                now_ns = time.monotonic_ns()
                if args.duration > 0 and (now_ns - start_ns) >= int(args.duration * 1e9):
                    break
                if now_ns < next_tick_ns:
                    time.sleep(min(0.25, (next_tick_ns - now_ns) / 1e9))
                    continue

                seq += 1
                offset = ((seq - 1) % args.slots) * args.block_bytes
                struct.pack_into("<Q", payload, 0, seq)
                ts_utc = utc_now()
                ts_mono = time.monotonic_ns()
                latency_ms = None
                status = "OK"
                err = None

                t0 = time.perf_counter_ns()
                try:
                    os.lseek(fd, offset, os.SEEK_SET)
                    view = memoryview(payload)
                    written = 0
                    while written < args.block_bytes:
                        written += os.write(fd, view[written:])
                    os.fsync(fd)
                    latency_ms = (time.perf_counter_ns() - t0) / 1e6
                except OSError as exc:
                    status = "ERROR"
                    err = str(exc.errno)

                rec = {
                    "probe_seq": seq,
                    "utc": ts_utc,
                    "mono_ns": ts_mono,
                    "block_bytes": args.block_bytes,
                    "sync_latency_ms": latency_ms,
                    "status": status,
                    "error_code": err,
                }
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fh.flush()

                next_tick_ns += interval_ns
                if next_tick_ns < time.monotonic_ns():
                    next_tick_ns = time.monotonic_ns() + interval_ns
    finally:
        os.close(fd)
        if probe_file.exists():
            probe_file.unlink()


if __name__ == "__main__":
    main()
