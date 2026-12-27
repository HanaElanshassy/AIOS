import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from io_work.src.pipeline import (
    EventConfig, baseline_scores, build_causal_features,
    evaluate_run_alerts, label_run, poisson_upper_bounds,
)


def make_run(n=60, onset=35, event_len=6):
    psi_1s = np.full(n, 0.5, dtype=float)
    psi_avg10 = np.full(n, 0.5, dtype=float)
    dirty = np.full(n, 1e6, dtype=float)
    for t in range(onset - 8, onset):
        s = t - (onset - 8) + 1
        dirty[t], psi_1s[t], psi_avg10[t] = (1 + 5 * s) * 1e6, 1.0 + 0.8 * s, 0.5 + 0.4 * s
    psi_1s[onset : onset + event_len] = 18.0
    psi_avg10[onset : onset + event_len] = 12.0
    return pd.DataFrame({
        "seq_no": np.arange(1, n + 1), "quality_overall": ["OK"] * n,
        "psi_io_some_pct_1s": psi_1s, "psi_io_some_avg10": psi_avg10,
        "psi_io_full_pct_1s": psi_1s * 0.5, "dirty_bytes": dirty,
        "writeback_bytes": dirty * 0.2, "mem_available_bytes": np.full(n, 2e9),
        "read_bytes_s": np.full(n, 1e4), "write_bytes_s": dirty * 0.5,
        "read_ios_s": np.full(n, 10.0), "write_ios_s": np.full(n, 200.0),
        "busy_ms_s": np.where(psi_1s > 5, 800.0, 20.0),
        "weighted_io_ms_s": np.where(psi_1s > 5, 1600.0, 20.0),
        "disk_inflight": np.where(psi_1s > 5, 16.0, 0.0),
        "iowait_pct": np.where(psi_1s > 5, 35.0, 1.0),
        "procs_blocked": np.where(psi_1s > 5, 3.0, 0.0), "cpu_pct": np.full(n, 15.0),
    })


class PipelineTests(unittest.TestCase):
    def test_label_run_first_tick_and_exclusions(self):
        cfg = EventConfig(enter_pct=10.0, enter_k=3, exit_pct=5.0, exit_m=5, horizon_s=5)
        labeled, events = label_run(make_run(), cfg)
        self.assertEqual(events, [(35, 40)])
        self.assertTrue((labeled.loc[30:34, "y_onset"] == 1).all())
        self.assertTrue((labeled.loc[35:40, "y_onset"] == -1).all())
        self.assertTrue((labeled.loc[55:59, "y_onset"] == -1).all())

    def test_strict_causality(self):
        df1 = make_run()
        df2 = df1.copy()
        df2.loc[26:, ["dirty_bytes", "psi_io_some_pct_1s", "busy_ms_s"]] = 9.9e9
        f1, cols = build_causal_features(df1, window_s=10)
        f2, _ = build_causal_features(df2, window_s=10)
        np.testing.assert_allclose(f1.loc[25, cols].to_numpy(float), f2.loc[25, cols].to_numpy(float))

    def test_gap_invalidates_window(self):
        df = make_run(n=40, onset=30)
        df.loc[15, "quality_overall"] = "GAP"
        feats, cols = build_causal_features(df, window_s=10)
        self.assertTrue((~feats.loc[15:24, "window_valid"]).all())
        self.assertTrue(feats.loc[15:24, cols].isna().all().all())
        self.assertTrue(feats.loc[25, "window_valid"])

    def test_early_warning_vs_persistence(self):
        cfg = EventConfig(horizon_s=10, window_s=10, cooldown_s=20, match_window_s=15)
        labeled, events = label_run(make_run(), cfg)
        feats, _ = build_causal_features(labeled, window_s=10)
        b = baseline_scores(feats, window_s=10)
        r_pers = evaluate_run_alerts(b["persistence"], feats["window_valid"].to_numpy(), labeled["in_event"].to_numpy(), events, "ramp", 10.0, cfg)
        self.assertEqual(r_pers["n_hits"], 0)
        early = np.zeros(len(labeled))
        early[30:35] = 0.9
        r_early = evaluate_run_alerts(early, feats["window_valid"].to_numpy(), labeled["in_event"].to_numpy(), events, "ramp", 0.5, cfg)
        self.assertEqual((r_early["n_hits"], r_early["lead_times"], r_early["n_false_alerts"]), (1, [5], 0))

    def test_poisson_bounds(self):
        ub1, ubg = poisson_upper_bounds(0, 3.0)
        self.assertAlmostEqual(ub1, 0.9986, places=3)
        self.assertAlmostEqual(ubg, 1.2296, places=3)


if __name__ == "__main__":
    unittest.main()
