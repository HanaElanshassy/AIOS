import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "io_work" / "scripts"))

import capture_run
from io_work.src.adapter import DiskIOInferenceAdapter
from io_work.src.pipeline import load_runs_from_dir


def write_synthetic_db(db_path: Path, run_id: str, split_tag: str, category: str, n: int = 130, with_events: bool = False, probe_jsonl: Path = None):
    conn = capture_run.init_db(db_path)
    conn.execute(
        """INSERT INTO run_meta
           (run_id, host_alias, category, workload_label, split_tag, os_release, kernel_release,
            target_dev_key, scheduler, interval_s, sync_probe_enabled, start_utc, end_utc)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id, "host-test", category, f"synth_{category}", split_tag,
            "Ubuntu 26.10", "6.14.0-test", "8:0", "[mq-deadline] none",
            1.0, 1 if probe_jsonl else 0, "2026-12-27T00:00:00Z", "2026-12-27T00:02:10Z",
        ),
    )
    rows = []
    t0_ns = 10_000_000_000
    onsets = (45, 95) if with_events else ()
    for i in range(n):
        psi1s, avg10, dirty, wb, busy, infl = 0.5, 0.5, 2_000_000, 100_000, 15.0, 0
        for o in onsets:
            if o - 8 <= i < o:
                step = i - (o - 8) + 1
                psi1s, avg10 = 1.0 + 0.9 * step, 0.8 + 0.5 * step
                dirty, wb = (2 + 12 * step) * 1_000_000, step * 2_000_000
                busy, infl = 80.0 * step, step * 2
            elif o <= i < o + 6:
                psi1s, avg10 = 22.0, 14.0
                dirty, wb = 120_000_000, 40_000_000
                busy, infl = 950.0, 24

        frame = {
            "utc": "2026-12-27T00:00:00+00:00",
            "mono_ns": t0_ns + i * 1_000_000_000,
            "quality": {},
            "host": {
                "psi": {
                    "io": {
                        "some": {"avg10_pct": avg10, "avg60_pct": avg10 * 0.5, "total_us": i * 1000},
                        "full": {"avg10_pct": avg10 * 0.3, "avg60_pct": avg10 * 0.1, "total_us": i * 300},
                    }
                },
                "psi_rates": {
                    "io": {"some_us_s": psi1s * 10_000.0, "full_us_s": psi1s * 3_000.0},
                    "cpu": {"some_us_s": 5_000.0},
                    "memory": {"some_us_s": 0.0},
                },
                "memory_bytes": {"Dirty": dirty, "Writeback": wb, "MemAvailable": 4_000_000_000},
                "cpu_pct": {"cpu": 20.0 + (25.0 if psi1s > 10 else 0.0)},
                "iowait_pct": {"cpu": 1.0 + (30.0 if psi1s > 10 else 0.0)},
                "procs_running": 2,
                "procs_blocked": 3 if psi1s > 10 else 0,
                "disk_rates": {
                    "8:0": {
                        "read_bytes_s": 50_000.0, "write_bytes_s": float(dirty) * 0.5,
                        "read_ios_s": 10.0, "write_ios_s": 50.0 + infl * 15.0,
                        "busy_ms_s": busy, "weighted_io_ms_s": busy * 1.5,
                    }
                },
                "disk_inflight": {"8:0": infl},
            },
            "processes": [
                {"pid": 4242, "start_ticks": 999, "io_rates": {"read_bytes_s": 0.0, "write_bytes_s": float(dirty) * 0.5}}
            ],
        }
        rows.append(capture_run.extract_row(run_id, i + 1, frame, None if i == 0 else 1.0, 2.5, "8:0"))

    conn.executemany("INSERT INTO samples VALUES (" + ",".join(["?"] * 32) + ")", rows)
    conn.commit()
    if probe_jsonl is not None:
        capture_run.merge_probe_jsonl(conn, run_id, probe_jsonl)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()


class EndToEndSmokeTests(unittest.TestCase):
    def test_full_pipeline_scripts_and_adapter(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch, data_dir, out_dir = root / "scratch", root / "data", root / "artifacts"
            data_dir.mkdir()

            # 1. Live sync_probe.py CLI test
            probe_jsonl = root / "probe.jsonl"
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "io_work/scripts/sync_probe.py"),
                 "--scratch-dir", str(scratch), "--out-jsonl", str(probe_jsonl),
                 "--interval", "0.5", "--duration", "1.6"],
                check=True,
            )
            probe_lines = [json.loads(x) for x in probe_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertGreaterEqual(len(probe_lines), 2)
            self.assertEqual(probe_lines[0]["status"], "OK")
            self.assertEqual(list(scratch.glob(".sync_probe_*.bin")), [])

            # 2. Live workloads.py CLI test
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "io_work/scripts/workloads.py"),
                 "--mode", "quiet", "--scratch-dir", str(scratch),
                 "--lead-in", "0.3", "--burst-s", "0.3"],
                check=True,
            )

            # 3. Synthetic pilot + train + val + test SQLite databases
            write_synthetic_db(data_dir / "pilot_01_quiet.sqlite3", "pilot_01_quiet", "pilot", "quiet", with_events=False, probe_jsonl=probe_jsonl)
            write_synthetic_db(data_dir / "pilot_02_ramp.sqlite3", "pilot_02_ramp", "pilot", "ramp", with_events=True, probe_jsonl=probe_jsonl)
            for split in ("train", "val", "test"):
                write_synthetic_db(data_dir / f"{split}_quiet.sqlite3", f"{split}_quiet", split, "quiet", with_events=False)
                write_synthetic_db(data_dir / f"{split}_ramp.sqlite3", f"{split}_ramp", split, "ramp", with_events=True)

            # 4. analyze_pilots.py CLI test
            p_an = subprocess.run(
                [sys.executable, str(REPO_ROOT / "io_work/scripts/analyze_pilots.py"), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("priv_hits=0", p_an.stdout)
            self.assertIn("events= 2", p_an.stdout)

            # 5. train_eval.py CLI test
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "io_work/src/train_eval.py"),
                 "--data-dir", str(data_dir), "--out-dir", str(out_dir)],
                capture_output=True, text=True, check=True,
            )
            artifact, results_json = out_dir / "io_model.joblib", out_dir / "results.json"
            self.assertTrue(artifact.exists() and results_json.exists())
            res = json.loads(results_json.read_text(encoding="utf-8"))
            self.assertEqual(set(res["baselines"].keys()), {"persistence", "psi_threshold", "trend"})
            self.assertEqual(set(res["models"].keys()), {"logistic_regression", "random_forest", "xgboost"})

            # 6. DiskIOInferenceAdapter guard states
            adapter = DiskIOInferenceAdapter(artifact)
            _, df = load_runs_from_dir(data_dir, split_tag="test")[0]
            win = df.iloc[20 : 20 + adapter.window_s].copy()
            fresh_ns = int(win["mono_ns"].iloc[-1]) + 200_000_000

            r_ok = adapter.predict(win, now_mono_ns=fresh_ns)
            self.assertEqual(r_ok["data_quality_state"], "OK")
            self.assertEqual(r_ok["mode"], "ADVISORY_ONLY")
            self.assertTrue(0.0 <= r_ok["pressure_probability"] <= 1.0)
            self.assertEqual(adapter.predict(win.iloc[:3], now_mono_ns=fresh_ns)["data_quality_state"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(adapter.predict(win, now_mono_ns=int(win["mono_ns"].iloc[-1]) + 10_000_000_000)["data_quality_state"], "STALE")
            win_gap = win.copy()
            win_gap.iloc[5, win_gap.columns.get_loc("quality_overall")] = "GAP"
            self.assertEqual(adapter.predict(win_gap, now_mono_ns=fresh_ns)["data_quality_state"], "DEGRADED")

            # 7. benchmark_overhead.py CLI test
            p_bench = subprocess.run(
                [sys.executable, str(REPO_ROOT / "io_work/scripts/benchmark_overhead.py"),
                 "--artifact", str(artifact), "--data-dir", str(data_dir), "--iters", "25"],
                capture_output=True, text=True, check=True,
            )
            bench_out = json.loads(p_bench.stdout)
            self.assertIn("latency_p95_ms", bench_out)
            self.assertIn("rss_mib", bench_out)


if __name__ == "__main__":
    unittest.main()
