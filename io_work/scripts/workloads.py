#!/usr/bin/env python3
"""Non-root Disk I/O & confounder workload generator (uses fio/stress-ng if present, else Python)."""
import argparse
import multiprocessing as mp
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

STOP = False


def _stop(signum, frame):
    global STOP
    STOP = True


def check_free_space(scratch_dir: Path, min_gib: float = 4.0):
    scratch_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(scratch_dir).free / (1024 ** 3)
    if free_gib < min_gib:
        raise SystemExit(f"Abort: only {free_gib:.2f} GiB free in {scratch_dir} (need >= {min_gib} GiB).")


def sleep_interruptible(seconds: float):
    end = time.monotonic() + seconds
    while not STOP and time.monotonic() < end:
        time.sleep(min(0.25, max(0.0, end - time.monotonic())))


def _cpu_worker(duration_s: float):
    end = time.monotonic() + duration_s
    x = 1.0001
    while time.monotonic() < end:
        for _ in range(50_000):
            x = (x * 1.000001) % 997.0


def _ram_worker(mb: int, duration_s: float):
    buf = bytearray(mb * 1024 * 1024)
    page = 4096
    end = time.monotonic() + duration_s
    i = 0
    while time.monotonic() < end:
        buf[i % len(buf)] = (i // page) & 0xFF
        i += page
        if (i // page) % 4096 == 0:
            time.sleep(0.02)


def run_confounder(duration_s: float, ram_mb: int):
    if shutil.which("stress-ng"):
        cpus = max(1, (os.cpu_count() or 2) // 2)
        cmd = [
            "stress-ng", "--cpu", str(cpus), "--cpu-load", "80",
            "--vm", "1", "--vm-bytes", f"{ram_mb}M", "--vm-keep",
            "--timeout", f"{int(duration_s)}s", "--quiet",
        ]
        proc = subprocess.Popen(cmd)
        try:
            while proc.poll() is None and not STOP:
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        return

    cpus = max(1, (os.cpu_count() or 2) // 2)
    procs = [mp.Process(target=_cpu_worker, args=(duration_s,)) for _ in range(cpus)]
    procs.append(mp.Process(target=_ram_worker, args=(ram_mb, duration_s)))
    for p in procs:
        p.start()
    try:
        sleep_interruptible(duration_s)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=3)


def run_buffered_ramp(scratch_dir: Path, ramp_s: float, hold_s: float, max_mib: int, rng: random.Random):
    """Gradually increase buffered write rate to build Dirty/Writeback pages and trigger writeback stalls."""
    target = scratch_dir / f"ramp_{os.getpid()}.bin"
    chunk = os.urandom(1024 * 1024)  # 1 MiB incompressible bytes
    steps = max(4, int(ramp_s // 5))
    step_s = ramp_s / steps
    start_mb_s = rng.uniform(8.0, 20.0)
    peak_mb_s = rng.uniform(220.0, 500.0)
    written_mib = 0

    try:
        with target.open("wb", buffering=0) as fh:
            for s in range(steps):
                if STOP:
                    break
                frac = (s + 1) / steps
                rate_mb_s = start_mb_s + (peak_mb_s - start_mb_s) * (frac ** 1.6)
                t_step_end = time.monotonic() + step_s
                while not STOP and time.monotonic() < t_step_end:
                    t0 = time.monotonic()
                    if written_mib >= max_mib:
                        fh.seek(0)
                        written_mib = 0
                    fh.write(chunk)
                    written_mib += 1
                    dt = time.monotonic() - t0
                    want = 1.0 / rate_mb_s
                    if dt < want:
                        time.sleep(want - dt)

            # Hold at unthrottled buffered write + final fsync flush
            t_hold_end = time.monotonic() + hold_s
            while not STOP and time.monotonic() < t_hold_end:
                if written_mib >= max_mib:
                    fh.seek(0)
                    written_mib = 0
                fh.write(chunk)
                written_mib += 1
            if not STOP:
                os.fsync(fh.fileno())
    finally:
        if target.exists():
            target.unlink()


def _py_sync_writer(path_str: str, file_mb: int, block_bytes: int, duration_s: float, target_iops: float):
    payload = os.urandom(block_bytes)
    n_slots = max(1, (file_mb * 1024 * 1024) // block_bytes)
    fd = os.open(path_str, os.O_RDWR | os.O_CREAT, 0o600)
    rng = random.Random(os.getpid())
    end = time.monotonic() + duration_s
    try:
        while time.monotonic() < end:
            t0 = time.monotonic()
            off = rng.randrange(n_slots) * block_bytes
            os.lseek(fd, off, os.SEEK_SET)
            os.write(fd, payload)
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
            if target_iops > 0:
                want = 1.0 / target_iops
                dt = time.monotonic() - t0
                if dt < want:
                    time.sleep(want - dt)
    finally:
        os.close(fd)


def run_stepped_direct(scratch_dir: Path, duration_s: float, file_mib: int, rwmixread: int):
    target = scratch_dir / f"stepped_{os.getpid()}.bin"
    try:
        if shutil.which("fio"):
            # Preallocate once, then step up concurrent direct-I/O jobs via startdelay
            step = max(10, int(duration_s // 4))
            job_file = scratch_dir / f"stepped_{os.getpid()}.fio"
            job_txt = (
                f"[global]\nfilename={target}\nsize={file_mib}M\nioengine=psync\ndirect=1\n"
                f"time_based=1\nrw=randrw\nrwmixread={rwmixread}\nbs=4k\ngroup_reporting=1\n\n"
                f"[s1]\nnumjobs=1\nstartdelay=0\nruntime={int(duration_s)}\n\n"
                f"[s2]\nnumjobs=2\nstartdelay={step}\nruntime={max(10, int(duration_s - step))}\n\n"
                f"[s3]\nnumjobs=4\nstartdelay={step * 2}\nruntime={max(10, int(duration_s - step * 2))}\n\n"
                f"[s4]\nnumjobs=8\nstartdelay={step * 3}\nruntime={max(10, int(duration_s - step * 3))}\n"
            )
            job_file.write_text(job_txt, encoding="utf-8")
            proc = subprocess.Popen(["fio", str(job_file)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                while proc.poll() is None and not STOP:
                    time.sleep(0.25)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                if job_file.exists():
                    job_file.unlink()
            return

        # Pure-Python fallback: add sync-write workers every duration/4 seconds
        step = max(8.0, duration_s / 4.0)
        procs = []
        try:
            for stage, count in enumerate((1, 2, 4, 6)):
                if STOP:
                    break
                rem = max(5.0, duration_s - stage * step)
                for j in range(count):
                    p = mp.Process(
                        target=_py_sync_writer,
                        args=(str(scratch_dir / f"step_{os.getpid()}_{stage}_{j}.bin"), 128, 4096, rem, 0.0),
                    )
                    p.start()
                    procs.append(p)
                sleep_interruptible(step)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=3)
            for f in scratch_dir.glob(f"step_{os.getpid()}_*.bin"):
                f.unlink()
    finally:
        if target.exists():
            target.unlink()


def run_spike(scratch_dir: Path, duration_s: float, file_mib: int, rwmixread: int):
    target = scratch_dir / f"spike_{os.getpid()}.bin"
    try:
        if shutil.which("fio"):
            cmd = [
                "fio", f"--name=spike", f"--filename={target}", f"--size={file_mib}M",
                "--ioengine=psync", "--direct=0", "--fsync=1", "--rw=randwrite",
                "--bs=4k", "--numjobs=8", "--time_based=1", f"--runtime={int(duration_s)}",
                "--group_reporting=1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                while proc.poll() is None and not STOP:
                    time.sleep(0.25)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
            return

        procs = [
            mp.Process(
                target=_py_sync_writer,
                args=(str(scratch_dir / f"spk_{os.getpid()}_{j}.bin"), 128, 4096, duration_s, 0.0),
            )
            for j in range(8)
        ]
        for p in procs:
            p.start()
        try:
            sleep_interruptible(duration_s)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=3)
            for f in scratch_dir.glob(f"spk_{os.getpid()}_*.bin"):
                f.unlink()
    finally:
        if target.exists():
            target.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["quiet", "confounder", "ramp", "stepped_direct", "spike", "mixed"])
    ap.add_argument("--scratch-dir", type=Path, default=Path.home() / "aios_bench")
    ap.add_argument("--lead-in", type=float, default=60.0)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--burst-s", type=float, default=75.0)
    ap.add_argument("--gap-s", type=float, default=75.0)
    ap.add_argument("--max-mib", type=int, default=1536)
    ap.add_argument("--ram-mb", type=int, default=1024)
    ap.add_argument("--rwmixread", type=int, default=70)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SystemExit("Refusing to run workloads as root.")

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    rng = random.Random(args.seed)
    if args.mode not in ("quiet", "confounder"):
        check_free_space(args.scratch_dir, min_gib=4.0)

    sleep_interruptible(args.lead_in)
    if STOP:
        return

    if args.mode == "quiet":
        sleep_interruptible(args.burst_s)
        return

    for c in range(args.cycles):
        if STOP:
            break
        if args.mode == "confounder":
            run_confounder(args.burst_s, args.ram_mb)
        elif args.mode == "ramp":
            ramp_s = rng.uniform(args.burst_s * 0.45, args.burst_s * 0.7)
            hold_s = max(10.0, args.burst_s - ramp_s)
            run_buffered_ramp(args.scratch_dir, ramp_s, hold_s, args.max_mib, rng)
        elif args.mode == "stepped_direct":
            run_stepped_direct(args.scratch_dir, args.burst_s, min(args.max_mib, 1024), args.rwmixread)
        elif args.mode == "spike":
            run_spike(args.scratch_dir, args.burst_s, min(args.max_mib, 512), args.rwmixread)
        elif args.mode == "mixed":
            p_cpu = mp.Process(target=_cpu_worker, args=(args.burst_s,))
            p_cpu.start()
            try:
                if c % 2 == 0:
                    run_buffered_ramp(args.scratch_dir, args.burst_s * 0.6, args.burst_s * 0.4, args.max_mib, rng)
                else:
                    run_stepped_direct(args.scratch_dir, args.burst_s, min(args.max_mib, 1024), args.rwmixread)
            finally:
                if p_cpu.is_alive():
                    p_cpu.terminate()
                p_cpu.join(timeout=3)

        if c < args.cycles - 1 and not STOP:
            jitter = rng.uniform(0.85, 1.15)
            sleep_interruptible(args.gap_s * jitter)


if __name__ == "__main__":
    main()
