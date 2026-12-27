"""Linux procfs capture. No names, command lines, environments or paths exported."""

import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROC = Path("/proc")
CGROUP = Path("/sys/fs/cgroup")
SYS_BLOCK = Path("/sys/block")
SKIP_DISK_PREFIXES = ("loop", "ram", "zram", "sr", "fd", "dm-")
WHOLE_DISK_RE = re.compile(r"(?:[svxh]d[a-z]+|nvme\d+n\d+|mmcblk\d+|vd[a-z]+|xvd[a-z]+)")


def natural(text):
    n = int(text)
    if n < 0:
        raise ValueError("negative counter")
    return n


def counters(path):
    data = {}
    for line in path.read_text().splitlines():
        name, _, value = line.partition(":")
        if value.strip().split() and value.split()[0].isdigit():
            data[name] = natural(value.split()[0])
    return data


def psi(path):
    result = {}
    for line in path.read_text().splitlines():
        kind, *fields = line.split()
        if path.name == "cpu" and kind == "full":
            continue
        vals = dict(field.split("=") for field in fields)
        row = {"total_us": natural(vals["total"])}
        for key in ("avg10", "avg60", "avg300"):
            pct = float(vals[key])
            if not 0 <= pct <= 100:
                raise ValueError("invalid pressure")
            row[key + "_pct"] = pct
        if kind in result or kind not in ("some", "full"):
            raise ValueError("invalid PSI channel")
        result[kind] = row
    if "some" not in result:
        raise ValueError("missing pressure")
    if path.name == "cpu":
        result.update(full=None, full_status="undefined_scope")
    elif "full" not in result:
        result.update(full=None, full_status="unavailable")
    return result


def process_stat(path):
    # comm can legally contain spaces and closing parentheses.
    f = path.read_bytes().rsplit(b") ", 1)[1].split()
    return (
        natural(f[19]),
        f[0].decode(),
        natural(f[11]) + natural(f[12]),
        natural(f[21]),
    )


def io_totals(path):
    c = counters(path)
    return {"read_bytes": c["read_bytes"], "write_bytes": c["write_bytes"]}


def reason(exc):
    if isinstance(exc, PermissionError):
        return "denied"
    if isinstance(exc, FileNotFoundError):
        return "unavailable"
    return "read_error" if isinstance(exc, OSError) else "invalid"


ERRORS = (OSError, ValueError, KeyError, IndexError)


def read(fn, quality, name):
    try:
        return fn()
    except ERRORS as exc:
        quality[name] = reason(exc)
        return None


def rates(now, old, elapsed, quality, name):
    if now is None:
        quality[name] = "unavailable"
        return None
    if old is None:
        quality[name] = "warmup"
        return None
    if elapsed <= 0 or any(now[k] < old[k] for k in now):
        quality[name] = "reset"
        return None
    return {k + "_s": (v - old[k]) / elapsed for k, v in now.items()}


def is_whole_disk(name, sys_block=None):
    if name.startswith(SKIP_DISK_PREFIXES):
        return False
    if sys_block is not None and sys_block.is_dir():
        return (sys_block / name).exists()
    return bool(WHOLE_DISK_RE.fullmatch(name))


def _disk_rows(path, whole_only=True, sys_block=None):
    if sys_block is None and path == PROC / "diskstats":
        sys_block = SYS_BLOCK
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 10:
            continue
        if whole_only and not is_whole_disk(f[2], sys_block=sys_block):
            continue
        if not whole_only and f[2].startswith(("loop", "ram")):
            continue
        yield f


def disk_stats(path, whole_only=True, sys_block=None):
    result = {}
    for f in _disk_rows(path, whole_only=whole_only, sys_block=sys_block):
        row = {
            "read_ios": natural(f[3]),
            "read_bytes": natural(f[5]) * 512,
            "write_ios": natural(f[7]),
            "write_bytes": natural(f[9]) * 512,
        }
        if len(f) >= 14:
            row["busy_ms"] = natural(f[12])
            row["weighted_io_ms"] = natural(f[13])
        result[f[0] + ":" + f[1]] = row
    return result


def disk_inflight(path, whole_only=True, sys_block=None):
    result = {}
    for f in _disk_rows(path, whole_only=whole_only, sys_block=sys_block):
        if len(f) >= 12:
            result[f[0] + ":" + f[1]] = natural(f[11])
    return result


def memory(path):
    m = counters(path)
    if not 0 <= m["MemAvailable"] <= m["MemTotal"] or not m["MemTotal"]:
        raise ValueError("memory")
    return {
        k: m[k] * 1024 if k in m else None
        for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Dirty", "Writeback")
    }


def capabilities():
    q = {}
    values = {
        "controllers": read(
            lambda: (CGROUP / "cgroup.controllers").read_text().split(),
            q,
            "controllers",
        ),
        "psi": {
            k: os.access(PROC / "pressure" / k, os.R_OK)
            for k in ("cpu", "memory", "io")
        },
        "kernel": os.uname().release,
        "systemd": Path("/run/systemd/system").exists(),
        "ebpf": "disabled",
        "quality": q,
    }
    values["os"] = read(
        lambda: next(
            (
                x.split("=", 1)[1].strip('"')
                for x in Path("/etc/os-release").read_text().splitlines()
                if x.startswith("PRETTY_NAME=")
            ),
            "unknown",
        ),
        q,
        "os",
    )
    values["project_target"] = "Ubuntu 26.10"
    values["target_release"] = (
        values["os"].split()[:2] == ["Ubuntu", "26.10"] if values["os"] else None
    )
    return values


def _psi_totals(psi_entry):
    if not psi_entry:
        return None
    out = {}
    for ch in ("some", "full"):
        if psi_entry.get(ch) and "total_us" in psi_entry[ch]:
            out[ch + "_us"] = psi_entry[ch]["total_us"]
    return out or None


def _proc_rank(item):
    io_r = item.get("io_rates")
    io_bps = (io_r["read_bytes_s"] + io_r["write_bytes_s"]) if io_r else -1.0
    cpu = item["cpu_pct"] if item.get("cpu_pct") is not None else -1.0
    return (io_bps, cpu, item.get("rss_bytes", 0))


class Collector:
    def __init__(self, pids=(), limit=128, proc=PROC):
        self.proc, self.pids, self.limit = proc, sorted(set(pids)), limit
        self.hz = os.sysconf("SC_CLK_TCK")
        self.page = os.sysconf("SC_PAGE_SIZE")
        self.run = uuid.uuid4().hex
        self.boot = (proc / "sys/kernel/random/boot_id").read_text().strip()
        self.last = None
        self.cpu = {}
        self.procs = {}

    def host(self, elapsed, q):
        host = {"cpu_pct": {}, "iowait_pct": {}, "psi": {}, "psi_rates": {}}
        current = {}
        for line in (self.proc / "stat").read_text().splitlines():
            key, *parts = line.split()
            if key in ("procs_running", "procs_blocked"):
                host[key] = natural(parts[0])
            if not key.startswith("cpu"):
                continue
            # Guest ticks are already included in user and nice.
            vals = list(map(natural, parts[:8]))
            current[key] = vals
            value = None
            iowait_value = None
            if key in self.cpu:
                # A decreasing iowait can be hidden by rising idle ticks.
                previous = self.cpu[key]
                delta = [a - b for a, b in zip(vals, previous)]
                if len(delta) == 8 and min(delta) >= 0 and sum(delta):
                    total = sum(delta)
                    value = 100 * (1 - (delta[3] + delta[4]) / total)
                    iowait_value = 100 * delta[4] / total
                else:
                    q[key] = "reset_or_no_ticks"
            else:
                q[key] = "warmup"
            host["cpu_pct"][key] = value
            host["iowait_pct"][key] = iowait_value
        self.cpu = current
        if "cpu" not in current:
            raise ValueError("missing aggregate CPU counters")
        old_psi_all = (self.last or {}).get("host", {}).get("psi") or {}
        for k in ("cpu", "memory", "io"):
            entry = read(lambda: psi(self.proc / "pressure" / k), q, "psi." + k)
            host["psi"][k] = entry
            now_tot = _psi_totals(entry)
            old_tot = _psi_totals(old_psi_all.get(k))
            if now_tot is not None:
                prev_tot = old_tot if old_tot and old_tot.keys() == now_tot.keys() else None
                host["psi_rates"][k] = rates(now_tot, prev_tot, elapsed, q, "psi_rates." + k)
            else:
                host["psi_rates"][k] = None
        host["memory_bytes"] = read(lambda: memory(self.proc / "meminfo"), q, "memory")
        vm = read(lambda: dict(
            (key, natural(value)) for key, value in
            (line.split() for line in (self.proc / "vmstat").read_text().splitlines())
            if key in {"pgfault", "pgmajfault", "pgscan_direct", "pgscan_kswapd",
                       "pgsteal_direct", "pgsteal_kswapd"}
        ), q, "vmstat")
        host["vmstat"] = vm
        previous = (self.last or {}).get("host", {}).get("vmstat")
        host["vmstat_rates"] = rates(
            vm, previous if previous and vm and previous.keys() == vm.keys() else None,
            elapsed, q, "vmstat_rates"
        )
        disks = read(lambda: disk_stats(self.proc / "diskstats"), q, "disks")
        inflight = read(lambda: disk_inflight(self.proc / "diskstats"), q, "disk_inflight")
        old = (self.last or {}).get("host", {}).get("disk_bytes") or {}
        host["disk_bytes"] = disks
        host["disk_inflight"] = inflight
        host["disk_rates"] = {
            k: rates(
                v,
                old.get(k) if old.get(k) and old[k].keys() == v.keys() else None,
                elapsed,
                q,
                "disk." + k,
            )
            for k, v in (disks or {}).items()
        }
        return host

    def sample(self):
        ts = time.monotonic_ns()
        elapsed = (ts - self.last["mono_ns"]) / 1e9 if self.last else 0
        data = dict(
            version=1,
            run=self.run,
            boot=self.boot,
            mono_ns=ts,
            utc=datetime.now(timezone.utc).isoformat(),
            quality={},
            processes=[],
        )
        data["host"] = self.host(elapsed, data["quality"])
        if self.pids:
            scan_pids = self.pids[: self.limit]
            omitted_base = max(0, len(self.pids) - self.limit)
        else:
            scan_pids = sorted(
                int(p.name) for p in self.proc.iterdir() if p.name.isdecimal()
            )
            omitted_base = 0
        current = {}
        candidates = []
        for pid in scan_pids:
            folder = self.proc / str(pid)
            q = {}
            try:
                start, state, ticks, rss = process_stat(folder / "stat")
                io = read(lambda: io_totals(folder / "io"), q, "io")
                if process_stat(folder / "stat")[0] != start:
                    raise ValueError("identity changed")
            except ERRORS as exc:
                data["quality"][str(pid)] = reason(exc)
                continue
            key = pid, start
            prev = self.procs.get(key, {})
            cpu = rates({"ticks": ticks}, prev.get("cpu"), elapsed, q, "cpu")
            item = dict(
                pid=pid,
                start_ticks=start,
                state=state,
                rss_bytes=rss * self.page,
                cpu_pct=100 * cpu["ticks_s"] / self.hz if cpu else None,
                io=io,
                io_rates=rates(io, prev.get("io"), elapsed, q, "io_rates"),
                quality=q,
            )
            current[key] = {"cpu": {"ticks": ticks}, "io": io}
            candidates.append(item)
        if not self.pids:
            candidates.sort(key=_proc_rank, reverse=True)
            data["omitted"] = max(0, len(candidates) - self.limit)
            data["processes"] = candidates[: self.limit]
        else:
            data["omitted"] = omitted_base
            data["processes"] = candidates
        self.last, self.procs = data, current
        return data
