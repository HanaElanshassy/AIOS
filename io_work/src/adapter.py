"""Advisory-only Disk I/O GenericInferenceAdapter + PredictionOutputGuard (SRS 1.4, 1.5.5)."""
import time
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd

from io_work.src.pipeline import build_causal_features


class DiskIOInferenceAdapter:
    """Consumes a bounded recent window and returns validated advisory predictions."""

    def __init__(self, artifact_path: Path, max_staleness_s: float = 3.0):
        art = joblib.load(artifact_path)
        self.model_name = art["model_name"]
        self.model = art["model"]
        self.feature_cols: List[str] = art["feature_cols"]
        self.threshold: float = float(art["threshold"])
        self.window_s: int = int(art["config"]["window_s"])
        self.horizon_s: int = int(art["config"]["horizon_s"])
        self.val_median_lead_s: float = float(art["validation_median_lead_time_s"])
        self.max_staleness_s = max_staleness_s

    def predict(self, window_df: pd.DataFrame, now_mono_ns: Optional[int] = None) -> dict:
        now_ns = time.monotonic_ns() if now_mono_ns is None else now_mono_ns
        base = {
            "resource": "io",
            "mode": "ADVISORY_ONLY",
            "model_version": self.model_name,
            "predicted_horizon_s": self.horizon_s,
            "validation_median_lead_time_s": self.val_median_lead_s,
            "pressure_probability": None,
            "predicted_onset": False,
            "recommendation": "LEAVE",
            "top_io_process": None,
            "data_quality_state": "DEGRADED",
            "reason": None,
        }

        if window_df is None or len(window_df) < self.window_s:
            base["data_quality_state"] = "INSUFFICIENT_EVIDENCE"
            base["reason"] = f"need>={self.window_s}_samples"
            return base

        tail = window_df.tail(self.window_s).reset_index(drop=True)
        last_mono = int(tail["mono_ns"].iloc[-1])
        age_s = (now_ns - last_mono) / 1e9
        if age_s < 0 or age_s > self.max_staleness_s:
            base["data_quality_state"] = "STALE"
            base["reason"] = f"sample_age_{age_s:.2f}s"
            return base

        feats, _ = build_causal_features(tail, window_s=self.window_s)
        if not bool(feats["window_valid"].iloc[-1]):
            base["data_quality_state"] = "DEGRADED"
            base["reason"] = "invalid_or_gapped_window"
            return base

        x = feats[self.feature_cols].iloc[[-1]].to_numpy(dtype=float)
        prob = float(self.model.predict_proba(x)[0, 1])

        # PredictionOutputGuard: verify probability bounds
        if not (0.0 <= prob <= 1.0) or not np.isfinite(prob):
            base["data_quality_state"] = "DEGRADED"
            base["reason"] = "invalid_model_output"
            return base

        onset = prob >= self.threshold
        top_proc = None
        if "top_io_pid" in tail.columns and pd.notna(tail["top_io_pid"].iloc[-1]):
            top_proc = {
                "pid": int(tail["top_io_pid"].iloc[-1]),
                "start_ticks": int(tail["top_io_start_ticks"].iloc[-1]),
                "io_bytes_s": float(tail["top_io_bytes_s"].iloc[-1]),
            }

        base.update({
            "pressure_probability": round(prob, 6),
            "predicted_onset": bool(onset),
            "recommendation": "ADVISORY_IO_WARNING" if onset else "LEAVE",
            "top_io_process": top_proc,
            "data_quality_state": "OK",
            "reason": "onset_probability_above_threshold" if onset else "below_threshold",
            "window_start_mono_ns": int(tail["mono_ns"].iloc[0]),
            "window_end_mono_ns": last_mono,
        })
        return base
