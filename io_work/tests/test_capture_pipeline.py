import unittest
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "io_work" / "scripts"))

import analyze_pilots
import capture_run


class CaptureAndOnsetTests(unittest.TestCase):
    def test_onset_stamped_at_first_confirmation_tick(self):
        # Quiet 0..4, >=10% at ticks 5,6,7,8, <5% at ticks 9..13
        series = [0.0, 1.0, 2.0, 3.0, 4.0, 12.0, 15.0, 20.0, 18.0, 1.0, 1.0, 0.5, 0.0, 0.0]
        events = analyze_pilots.detect_events(series, enter_pct=10.0, enter_k=3, exit_pct=5.0, exit_m=5)
        self.assertEqual(events, [(5, 8)])

    def test_short_blip_below_k_does_not_trigger_event(self):
        series = [0.0, 12.0, 14.0, 2.0, 0.0]
        events = analyze_pilots.detect_events(series, enter_pct=10.0, enter_k=3, exit_pct=5.0, exit_m=5)
        self.assertEqual(events, [])

    def test_gap_tick_nullifies_derived_rates(self):
        frame = {
            "utc": "2026-12-27T00:00:00+00:00",
            "mono_ns": 5_000_000_000,
            "quality": {},
            "host": {
                "psi": {"io": {"some": {"avg10_pct": 1.0, "avg60_pct": 0.5}, "full": {"avg10_pct": 0.0}}},
                "psi_rates": {"io": {"some_us_s": 50000.0, "full_us_s": 0.0}},
                "memory_bytes": {"Dirty": 4096, "Writeback": 0, "MemAvailable": 100000},
                "cpu_pct": {"cpu": 25.0},
                "iowait_pct": {"cpu": 5.0},
                "procs_running": 2,
                "procs_blocked": 1,
                "disk_rates": {"8:0": {"read_bytes_s": 100.0, "write_bytes_s": 200.0}},
                "disk_inflight": {"8:0": 3},
            },
            "processes": [],
        }
        row = capture_run.extract_row("r1", 2, frame, dt_s=4.0, max_gap_s=2.5, target_dev_key="8:0")
        self.assertEqual(row[5], "GAP")        # quality_overall
        self.assertIsNone(row[10])             # psi_io_some_pct_1s nullified
        self.assertIsNone(row[21])             # read_bytes_s nullified


if __name__ == "__main__":
    unittest.main()
