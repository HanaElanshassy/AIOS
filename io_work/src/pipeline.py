"""Shared Disk I/O onset labeler, causal feature builder, baselines, and event-level scorer."""
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import chi2
except ImportError:
    chi2 = None

BASE_SIGNALS = [
    "psi_io_some_pct_1s", "psi_io_some_avg10", "psi_io_full_pct_1s",
    "dirty_bytes", "writeback_bytes", "mem_available_bytes",
    "read_bytes_s", "write_bytes_s", "read_ios_s", "write_ios_s",
    "busy_ms_s", "weighted_io_ms_s", "disk_inflight",
    "iowait_pct", "procs_blocked", "cpu_pct",
]

ROLL_SIGNALS = [
    "psi_io_some_pct_1s", "psi_io_some_avg10", "dirty_bytes", "writeback_bytes",
    "total_io_bps", "total_iops", "busy_ms_s", "weighted_io_ms_s",
    "disk_inflight", "iowait_pct", "procs_blocked",
]


@dataclass(frozen=True)
class EventConfig:
    enter_pct: float = 10.0
    enter_k: int = 3
    exit_pct: float = 5.0
    exit_m: int = 5
    horizon_s: int = 10
    window_s: int = 10
    cooldown_s: int = 30
    match_window_s: int = 30


def load_runs_from_dir(data_dir: Path, split_tag: Optional[str] = None) -> List[Tuple[dict, pd.DataFrame]]:
    runs = []
    cols = (
        "run_id,seq_no,utc,mono_ns,dt_s,quality_overall,invalid_reason,"
        "psi_io_some_avg10,psi_io_some_avg60,psi_io_full_avg10,"
        "psi_io_some_pct_1s,psi_io_full_pct_1s,psi_cpu_some_pct_1s,psi_mem_some_pct_1s,"
        "dirty_bytes,writeback_bytes,mem_available_bytes,"
        "cpu_pct,iowait_pct,procs_running,procs_blocked,"
        "read_bytes_s,write_bytes_s,read_ios_s,write_ios_s,"
        "busy_ms_s,weighted_io_ms_s,disk_inflight,"
        "top_io_pid,top_io_start_ticks,top_io_bytes_s"
    )
    for db_path in sorted(data_dir.glob("*.sqlite3")):
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        meta_row = conn.execute("SELECT * FROM run_meta LIMIT 1").fetchone()
        if meta_row is None:
            conn.close()
            continue
        meta = dict(meta_row)
        if split_tag is not None and meta.get("split_tag") != split_tag:
            conn.close()
            continue
        df = pd.read_sql_query(f"SELECT {cols} FROM samples ORDER BY seq_no", conn)
        conn.close()
        if not df.empty:
            runs.append((meta, df))
    return runs


def detect_events(
    psi_vals: Sequence[Optional[float]],
    quality_vals: Optional[Sequence[str]] = None,
    enter_pct: float = 10.0,
    enter_k: int = 3,
    exit_pct: float = 5.0,
    exit_m: int = 5,
) -> List[Tuple[int, int]]:
    events: List[Tuple[int, int]] = []
    in_event, above_run, below_run, onset_idx = False, 0, 0, None
    for i, raw_v in enumerate(psi_vals):
        q_ok = True if quality_vals is None else (quality_vals[i] == "OK")
        valid_v = q_ok and raw_v is not None and not (isinstance(raw_v, float) and math.isnan(raw_v))
        high = valid_v and (float(raw_v) >= enter_pct)
        low = valid_v and (float(raw_v) < exit_pct)
        if not in_event:
            if high:
                above_run += 1
                if above_run >= enter_k:
                    in_event, onset_idx, below_run = True, i - enter_k + 1, 0
            else:
                above_run = 0
        else:
            if low:
                below_run += 1
                if below_run >= exit_m:
                    events.append((onset_idx, i - exit_m))
                    in_event, above_run, below_run = False, 0, 0
            elif valid_v:
                below_run = 0
    if in_event and onset_idx is not None:
        events.append((onset_idx, len(psi_vals) - 1))
    return events


def label_run(df: pd.DataFrame, cfg: EventConfig) -> Tuple[pd.DataFrame, List[Tuple[int, int]]]:
    n = len(df)
    events = detect_events(
        df["psi_io_some_pct_1s"].tolist(),
        df["quality_overall"].tolist() if "quality_overall" in df.columns else None,
        cfg.enter_pct, cfg.enter_k, cfg.exit_pct, cfg.exit_m,
    )
    in_event = np.zeros(n, dtype=bool)
    for onset, end in events:
        in_event[onset : end + 1] = True
    y = np.zeros(n, dtype=np.int8)
    for onset, _ in events:
        y[max(0, onset - cfg.horizon_s) : onset] = 1
    y[in_event] = -1
    tail_start = max(0, n - cfg.horizon_s)
    y[tail_start:] = np.where(y[tail_start:] == 1, 1, -1)
    out = df.copy()
    out["in_event"] = in_event
    out["y_onset"] = y
    return out, events


def build_causal_features(df: pd.DataFrame, window_s: int = 10) -> Tuple[pd.DataFrame, List[str]]:
    work = pd.DataFrame(index=df.index)
    for col in BASE_SIGNALS:
        work[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    q_ok = (df["quality_overall"] == "OK").astype(np.int8) if "quality_overall" in df.columns else pd.Series(1, index=df.index)
    ok_window = q_ok.rolling(window_s, min_periods=window_s).min() == 1

    work["dirty_ratio"] = work["dirty_bytes"] / work["mem_available_bytes"].clip(lower=1.0)
    work["wb_ratio"] = work["writeback_bytes"] / (work["dirty_bytes"].clip(lower=0.0) + 1.0)
    work["total_io_bps"] = work["read_bytes_s"] + work["write_bytes_s"]
    work["total_iops"] = work["read_ios_s"] + work["write_ios_s"]
    work["read_share"] = work["read_bytes_s"] / (work["total_io_bps"].clip(lower=0.0) + 1.0)

    feat_cols: List[str] = []
    feats = pd.DataFrame(index=df.index)
    for col in (
        "psi_io_some_pct_1s", "psi_io_some_avg10", "psi_io_full_pct_1s",
        "dirty_bytes", "writeback_bytes", "dirty_ratio", "wb_ratio",
        "total_io_bps", "total_iops", "read_share", "busy_ms_s",
        "weighted_io_ms_s", "disk_inflight", "iowait_pct", "procs_blocked", "cpu_pct",
    ):
        feats[col] = work[col]
        feat_cols.append(col)

    slope_lag = min(5, max(1, window_s - 1))
    for col in ("psi_io_some_pct_1s", "dirty_bytes", "writeback_bytes", "total_io_bps", "busy_ms_s", "disk_inflight"):
        feats[f"{col}_d1"] = work[col] - work[col].shift(1)
        feats[f"{col}_slope{slope_lag}"] = (work[col] - work[col].shift(slope_lag)) / float(slope_lag)
        feat_cols.extend([f"{col}_d1", f"{col}_slope{slope_lag}"])

    for col in ROLL_SIGNALS:
        r = work[col].rolling(window_s, min_periods=window_s)
        feats[f"{col}_mean{window_s}"] = r.mean()
        feats[f"{col}_max{window_s}"] = r.max()
        feats[f"{col}_std{window_s}"] = r.std(ddof=0)
        feat_cols.extend([f"{col}_mean{window_s}", f"{col}_max{window_s}", f"{col}_std{window_s}"])

    finite_mask = np.isfinite(feats[feat_cols].to_numpy(dtype=float)).all(axis=1)
    window_valid = ok_window.to_numpy(dtype=bool) & finite_mask
    feats.loc[~window_valid, feat_cols] = np.nan
    feats["window_valid"] = window_valid
    return feats, feat_cols


def baseline_scores(feats: pd.DataFrame, window_s: int = 10) -> Dict[str, np.ndarray]:
    slope_lag = min(5, max(1, window_s - 1))
    return {
        "persistence": feats["psi_io_some_pct_1s"].to_numpy(dtype=float),
        "psi_threshold": feats["psi_io_some_avg10"].to_numpy(dtype=float),
        "trend": feats[f"psi_io_some_pct_1s_slope{slope_lag}"].to_numpy(dtype=float),
    }


def poisson_upper_bounds(k: int, hours: float, alpha: float = 0.05) -> Tuple[float, float]:
    if hours <= 0:
        return (float("inf"), float("inf"))
    if chi2 is not None:
        return (
            float(0.5 * chi2.ppf(1.0 - alpha, 2 * (k + 1)) / hours),
            float(0.5 * chi2.ppf(1.0 - alpha / 2.0, 2 * (k + 1)) / hours),
        )
    if k == 0:
        return (-math.log(alpha) / hours, -math.log(alpha / 2.0) / hours)
    return ((k + 1 + 1.64485 * math.sqrt(k + 1)) / hours, (k + 1 + 1.95996 * math.sqrt(k + 1)) / hours)


def _fire_alerts(scores, window_valid, in_event, threshold, cooldown_s, persist_ticks=1) -> List[int]:
    alerts, last_alert, streak = [], -10**9, 0
    for t in range(len(scores)):
        if in_event[t] or not window_valid[t] or not np.isfinite(scores[t]):
            streak = 0
            continue
        streak = streak + 1 if scores[t] >= threshold else 0
        if streak >= persist_ticks and (t - last_alert) >= cooldown_s:
            alerts.append(t)
            last_alert, streak = t, 0
    return alerts


def evaluate_run_alerts(scores, window_valid, in_event, events, category, threshold, cfg: EventConfig, persist_ticks=1) -> dict:
    alerts = _fire_alerts(scores, window_valid, in_event, threshold, cfg.cooldown_s, persist_ticks)
    matched, hits, lead_times = set(), 0, []
    for onset, _ in events:
        cands = [a for a in alerts if (onset - cfg.match_window_s) <= a < onset and a not in matched]
        if cands:
            matched.add(cands[0])
            hits += 1
            lead_times.append(onset - cands[0])
    fa = [a for a in alerts if a not in matched]
    hrs = int(np.sum(window_valid & (~in_event))) / 3600.0
    return {
        "category": category,
        "non_event_subtype": category if category in ("quiet", "confounder") else "inter_burst_gap",
        "n_events": len(events),
        "n_hits": hits,
        "lead_times": lead_times,
        "n_false_alerts": len(fa),
        "non_event_hours": hrs,
        "alerts": alerts,
    }


def aggregate_metrics(run_results: Sequence[dict], pr_auc: Optional[float] = None) -> dict:
    total_events = sum(r["n_events"] for r in run_results)
    total_hits = sum(r["n_hits"] for r in run_results)
    all_leads = [lt for r in run_results for lt in r["lead_times"]]
    total_fa = sum(r["n_false_alerts"] for r in run_results)
    total_hrs = sum(r["non_event_hours"] for r in run_results)
    ub_one, ub_garwood = poisson_upper_bounds(total_fa, total_hrs)

    by_subtype = {}
    for st in ("quiet", "confounder", "inter_burst_gap"):
        sub = [r for r in run_results if r["non_event_subtype"] == st]
        s_fa, s_hrs = sum(r["n_false_alerts"] for r in sub), sum(r["non_event_hours"] for r in sub)
        by_subtype[st] = {"false_alerts": s_fa, "hours": round(s_hrs, 3), "fa_per_hour": round(s_fa / s_hrs, 3) if s_hrs > 0 else None}

    by_category = {}
    for cat in sorted({r["category"] for r in run_results}):
        sub = [r for r in run_results if r["category"] == cat]
        c_ev, c_ht = sum(r["n_events"] for r in sub), sum(r["n_hits"] for r in sub)
        c_ls = [lt for r in sub for lt in r["lead_times"]]
        by_category[cat] = {
            "events": c_ev, "hits": c_ht,
            "recall": round(c_ht / c_ev, 4) if c_ev > 0 else None,
            "median_lead_s": round(float(np.median(c_ls)), 2) if c_ls else None,
        }

    return {
        "events": total_events, "hits": total_hits,
        "onset_recall": (total_hits / total_events) if total_events > 0 else float("nan"),
        "median_lead_s": float(np.median(all_leads)) if all_leads else 0.0,
        "false_alerts": total_fa, "non_event_hours": total_hrs,
        "fa_per_hour": (total_fa / total_hrs) if total_hrs > 0 else float("inf"),
        "fa_hr_ub95_one_sided": ub_one, "fa_hr_ub95_garwood": ub_garwood,
        "pr_auc": pr_auc, "fa_by_subtype": by_subtype, "by_category": by_category,
    }


def tune_threshold_on_val(val_items, cfg: EventConfig, max_fa_per_hour: float = 1.0, persist_ticks: int = 1):
    valid_scores = np.concatenate([
        it["scores"][it["window_valid"] & (~it["in_event"]) & np.isfinite(it["scores"])]
        for it in val_items if len(it["scores"]) > 0
    ])
    if len(valid_scores) == 0:
        return float("inf"), aggregate_metrics([])
    qs = np.concatenate([np.linspace(0.50, 0.95, 46), np.linspace(0.955, 0.9995, 90), np.array([1.0])])
    candidates = np.unique(np.quantile(valid_scores, qs))

    best_thr, best_key, best_metrics = float(candidates[-1]) + 1e-6, (-1.0, -1.0, -float("inf")), None
    for thr in candidates:
        res = [evaluate_run_alerts(it["scores"], it["window_valid"], it["in_event"], it["events"], it["category"], float(thr), cfg, persist_ticks) for it in val_items]
        m = aggregate_metrics(res)
        if m["fa_per_hour"] <= max_fa_per_hour:
            rec = m["onset_recall"] if not math.isnan(m["onset_recall"]) else 0.0
            key = (rec, m["median_lead_s"], -m["fa_per_hour"])
            if key > best_key:
                best_key, best_thr, best_metrics = key, float(thr), m
    if best_metrics is None:
        best_thr = float(np.max(valid_scores)) + 1e-6
        res = [evaluate_run_alerts(it["scores"], it["window_valid"], it["in_event"], it["events"], it["category"], best_thr, cfg, persist_ticks) for it in val_items]
        best_metrics = aggregate_metrics(res)
    return best_thr, best_metrics


def run_level_bootstrap_ci(run_results: Sequence[dict], n_boot: int = 1000, seed: int = 42) -> dict:
    if not run_results:
        return {"recall_ci95": [None, None], "median_lead_ci95": [None, None]}
    rng = np.random.default_rng(seed)
    n, recalls, leads = len(run_results), [], []
    for _ in range(n_boot):
        sample = [run_results[i] for i in rng.integers(0, n, size=n)]
        ev, ht = sum(r["n_events"] for r in sample), sum(r["n_hits"] for r in sample)
        if ev > 0:
            recalls.append(ht / ev)
        ls = [lt for r in sample for lt in r["lead_times"]]
        if ls:
            leads.append(float(np.median(ls)))
    return {
        "recall_ci95": [round(float(np.quantile(recalls, 0.025)), 4), round(float(np.quantile(recalls, 0.975)), 4)] if recalls else [None, None],
        "median_lead_ci95": [round(float(np.quantile(leads, 0.025)), 2), round(float(np.quantile(leads, 0.975)), 2)] if leads else [None, None],
    }
