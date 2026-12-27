import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gp1_demo.telemetry import (
    Collector,
    disk_inflight,
    disk_stats,
    memory,
    process_stat,
    psi,
    rates,
)


class TelemetryTests(unittest.TestCase):
    def test_rates_warmup_reset_and_valid(self):
        quality = {}
        self.assertIsNone(rates({"x": 5}, None, 1, quality, "x"))
        self.assertEqual(quality["x"], "warmup")
        self.assertIsNone(rates({"x": 4}, {"x": 5}, 1, quality, "x"))
        self.assertEqual(quality["x"], "reset")
        self.assertEqual(rates({"x": 9}, {"x": 5}, 2, quality, "x"), {"x_s": 2})

    def test_cpu_full_is_undefined(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "cpu"
            p.write_text("some avg10=1.00 avg60=2.00 avg300=3.00 total=4\n")
            result = psi(p)
            self.assertIsNone(result["full"])
            self.assertEqual(result["some"]["total_us"], 4)

    def test_process_name_with_parentheses(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "stat"
            fields = ["S"] + ["0"] * 21
            fields[11], fields[12], fields[19], fields[21] = "3", "4", "9", "2"
            p.write_bytes(b"42 (a ) name) " + " ".join(fields).encode())
            self.assertEqual(process_stat(p), (9, "S", 7, 2))

    def test_hidden_iowait_regression_and_recovery(self):
        with TemporaryDirectory() as d:
            proc = Path(d)
            collector = Collector.__new__(Collector)
            collector.cpu, collector.last, collector.proc = {}, None, proc

            def sample(user, idle, wait):
                (proc / "stat").write_text(f"cpu {user} 0 0 {idle} {wait} 0 0 0\n")
                quality = {}
                host = collector.host(1, quality)
                self.assertIsNone(host["psi"]["cpu"])
                self.assertEqual(quality["psi.cpu"], "unavailable")
                return host["cpu_pct"]["cpu"], host["iowait_pct"]["cpu"], quality.get("cpu")

            self.assertEqual(sample(1, 2, 5), (None, None, "warmup"))
            self.assertEqual(sample(2, 8, 4), (None, None, "reset_or_no_ticks"))
            self.assertEqual(sample(4, 10, 4), (50.0, 0.0, None))
            self.assertEqual(sample(6, 10, 6), (50.0, 50.0, None))

    def test_invalid_memory_rejected(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "meminfo"
            p.write_text("MemTotal: 10 kB\nMemAvailable: 11 kB\n")
            with self.assertRaises(ValueError):
                memory(p)

    def test_memory_includes_dirty_and_writeback(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "meminfo"
            p.write_text(
                "MemTotal: 1000 kB\nMemAvailable: 600 kB\n"
                "SwapTotal: 0 kB\nSwapFree: 0 kB\n"
                "Dirty: 64 kB\nWriteback: 16 kB\n"
            )
            m = memory(p)
            self.assertEqual(m["Dirty"], 64 * 1024)
            self.assertEqual(m["Writeback"], 16 * 1024)

    def test_diskstats_whole_disks_only_and_extended_fields(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "diskstats"
            p.write_text(
                "   7       0 loop0 1 0 2 3 4 0 5 6 0 7 8\n"
                "   8       0 sda 100 0 400 10 200 0 800 20 5 350 900\n"
                "   8       1 sda1 99 0 390 9 199 0 790 19 4 340 880\n"
                " 259       0 nvme0n1 50 0 100 5 60 0 200 6 3 120 240\n"
                " 259       1 nvme0n1p1 49 0 98 4 59 0 198 5 2 110 220\n"
            )
            stats = disk_stats(p)
            self.assertEqual(set(stats.keys()), {"8:0", "259:0"})
            self.assertEqual(stats["8:0"]["read_ios"], 100)
            self.assertEqual(stats["8:0"]["write_ios"], 200)
            self.assertEqual(stats["8:0"]["read_bytes"], 400 * 512)
            self.assertEqual(stats["8:0"]["write_bytes"], 800 * 512)
            self.assertEqual(stats["8:0"]["busy_ms"], 350)
            self.assertEqual(stats["8:0"]["weighted_io_ms"], 900)
            self.assertEqual(disk_inflight(p), {"8:0": 5, "259:0": 3})

    def test_sample_ranks_high_pid_heavy_io_process(self):
        with TemporaryDirectory() as d:
            proc = Path(d)
            (proc / "stat").write_text("cpu 10 0 0 90 0 0 0 0\nprocs_blocked 0\n")
            (proc / "pressure").mkdir()
            (proc / "pressure" / "io").write_text(
                "some avg10=0.00 avg60=0.00 avg300=0.00 total=1000\n"
                "full avg10=0.00 avg60=0.00 avg300=0.00 total=500\n"
            )

            def make_proc(pid, rbytes, wbytes):
                pd = proc / str(pid)
                pd.mkdir(exist_ok=True)
                fields = ["S"] + ["0"] * 21
                fields[19] = "100"
                (pd / "stat").write_bytes(f"{pid} (proc{pid}) ".encode() + " ".join(fields).encode())
                (pd / "io").write_text(f"read_bytes: {rbytes}\nwrite_bytes: {wbytes}\n")

            make_proc(10, 0, 0)
            make_proc(20, 100, 0)
            make_proc(5000, 0, 0)

            c = Collector.__new__(Collector)
            c.proc, c.pids, c.limit = proc, [], 2
            c.hz, c.page = 100, 4096
            c.run, c.boot = "run1", "boot1"
            c.last, c.cpu, c.procs = None, {}, {}

            c.sample()
            c.last["mono_ns"] -= 1_000_000_000  # deterministic 1s elapsed on Windows
            make_proc(5000, 0, 10_000_000)
            (proc / "stat").write_text("cpu 15 0 0 95 5 0 0 0\nprocs_blocked 2\n")
            (proc / "pressure" / "io").write_text(
                "some avg10=1.00 avg60=0.50 avg300=0.20 total=201000\n"
                "full avg10=0.50 avg60=0.20 avg300=0.10 total=100500\n"
            )
            frame = c.sample()
            self.assertEqual(frame["omitted"], 1)
            self.assertEqual(len(frame["processes"]), 2)
            self.assertEqual(frame["processes"][0]["pid"], 5000)
            self.assertIsNotNone(frame["host"]["psi_rates"]["io"]["some_us_s"])


if __name__ == "__main__":
    unittest.main()
