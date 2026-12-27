#!/usr/bin/env python3
"""Train baselines + LR/RF/XGBoost, tune on Val (<=1 FA/hr), evaluate once on held-out Test."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from io_work.src.pipeline import (
    EventConfig,
    aggregate_metrics,
    baseline_scores,
    build_causal_features,
    evaluate_run_alerts,
    label_run,
    load_runs_from_dir,
    run_level_bootstrap_ci,
    tune_threshold_on_val,
)


def prepare_split(runs, cfg: EventConfig):
    prepared = []
    feat_cols = None
    for meta, df in runs:
        labeled, events = label_run(df, cfg)
        feats, cols = build_causal_features(labeled, window_s=cfg.window_s)
        feat_cols = cols
        prepared.append({
            "run_id": meta["run_id"],
            "category": meta["category"],
            "events": events,
            "in_event": labeled["in_event"].to_numpy(dtype=bool),
            "y_onset": labeled["y_onset"].to_numpy(dtype=np.int8),
            "window_valid": feats["window_valid"].to_numpy(dtype=bool),
            "feats": feats,
            "X": feats[cols].to_numpy(dtype=float),
            "baselines": baseline_scores(feats, window_s=cfg.window_s),
        })
    return prepared, feat_cols


def stack_xy(items):
    xs, ys = [], []
    for it in items:
        mask = it["window_valid"] & (it["y_onset"] >= 0)
        if np.any(mask):
            xs.append(it["X"][mask])
            ys.append(it["y_onset"][mask])
    return np.vstack(xs), np.concatenate(ys)


def score_items(items, score_fn):
    out = []
    for it in items:
        s = score_fn(it)
        out.append({**it, "scores": s})
    return out


def compute_pr_auc(scored_items):
    ys, ss = [], []
    for it in scored_items:
        mask = it["window_valid"] & (it["y_onset"] >= 0) & np.isfinite(it["scores"])
        if np.any(mask):
            ys.append(it["y_onset"][mask])
            ss.append(it["scores"][mask])
    if not ys:
        return None
    y_all = np.concatenate(ys)
    if len(np.unique(y_all)) < 2:
        return None
    return float(average_precision_score(y_all, np.concatenate(ss)))


def eval_split(scored_items, threshold: float, cfg: EventConfig, with_ci: bool = False):
    run_res = [
        evaluate_run_alerts(
            it["scores"], it["window_valid"], it["in_event"],
            it["events"], it["category"], threshold, cfg,
        )
        for it in scored_items
    ]
    pr_auc = compute_pr_auc(scored_items)
    agg = aggregate_metrics(run_res, pr_auc=pr_auc)
    if with_ci:
        agg["bootstrap_ci95"] = run_level_bootstrap_ci(run_res, n_boot=1000, seed=42)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "io_work" / "artifacts")
    ap.add_argument("--enter-pct", type=float, default=10.0)
    ap.add_argument("--enter-k", type=int, default=3)
    ap.add_argument("--exit-pct", type=float, default=5.0)
    ap.add_argument("--exit-m", type=int, default=5)
    ap.add_argument("--horizon-s", type=int, default=10)
    ap.add_argument("--window-s", type=int, default=10)
    ap.add_argument("--cooldown-s", type=int, default=30)
    ap.add_argument("--max-fa-hr", type=float, default=1.0)
    args = ap.parse_args()

    cfg = EventConfig(
        enter_pct=args.enter_pct, enter_k=args.enter_k,
        exit_pct=args.exit_pct, exit_m=args.exit_m,
        horizon_s=args.horizon_s, window_s=args.window_s,
        cooldown_s=args.cooldown_s, match_window_s=max(args.horizon_s * 3, 30),
    )

    train_runs = load_runs_from_dir(args.data_dir, split_tag="train")
    val_runs = load_runs_from_dir(args.data_dir, split_tag="val")
    test_runs = load_runs_from_dir(args.data_dir, split_tag="test")
    if not train_runs or not val_runs or not test_runs:
        raise SystemExit(f"Need train/val/test runs in {args.data_dir} (found {len(train_runs)}/{len(val_runs)}/{len(test_runs)}).")

    train_items, feat_cols = prepare_split(train_runs, cfg)
    val_items, _ = prepare_split(val_runs, cfg)
    test_items, _ = prepare_split(test_runs, cfg)

    X_train, y_train = stack_xy(train_items)
    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    spw = neg / pos

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", n_jobs=2, random_state=42,
        ),
    }

    def predict_proba_item(model, it):
        out = np.full(len(it["X"]), np.nan, dtype=float)
        mask = it["window_valid"]
        if np.any(mask):
            out[mask] = model.predict_proba(it["X"][mask])[:, 1]
        return out

    results = {"config": cfg.__dict__, "baselines": {}, "models": {}}

    # 1. Evaluate 3 baselines (Persistence = reactive floor; PSI-threshold & Trend tuned on Val)
    pers_val = score_items(val_items, lambda it: it["baselines"]["persistence"])
    pers_test = score_items(test_items, lambda it: it["baselines"]["persistence"])
    results["baselines"]["persistence"] = {
        "threshold": cfg.enter_pct,
        "note": "Reactive floor (raw 1s PSI >= enter_pct)",
        "val": eval_split(pers_val, cfg.enter_pct, cfg, with_ci=False),
        "test": eval_split(pers_test, cfg.enter_pct, cfg, with_ci=True),
    }

    for bname in ("psi_threshold", "trend"):
        v_sc = score_items(val_items, lambda it, bn=bname: it["baselines"][bn])
        t_sc = score_items(test_items, lambda it, bn=bname: it["baselines"][bn])
        thr, val_m = tune_threshold_on_val(v_sc, cfg, max_fa_per_hour=args.max_fa_hr)
        val_m["pr_auc"] = compute_pr_auc(v_sc)
        results["baselines"][bname] = {
            "threshold": thr,
            "val": val_m,
            "test": eval_split(t_sc, thr, cfg, with_ci=True),
        }

    # 2. Train ML candidates, tune on Val, freeze threshold, evaluate once on Test
    best_name, best_key, best_artifact = None, (-1.0, -1.0), None
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        v_sc = score_items(val_items, lambda it, m=mdl: predict_proba_item(m, it))
        t_sc = score_items(test_items, lambda it, m=mdl: predict_proba_item(m, it))
        thr, val_m = tune_threshold_on_val(v_sc, cfg, max_fa_per_hour=args.max_fa_hr)
        val_m["pr_auc"] = compute_pr_auc(v_sc)
        test_m = eval_split(t_sc, thr, cfg, with_ci=True)
        results["models"][name] = {"threshold": thr, "val": val_m, "test": test_m}

        val_rec = val_m["onset_recall"] if not np.isnan(val_m["onset_recall"]) else 0.0
        key = (val_rec, val_m["median_lead_s"])
        if key > best_key:
            best_key = key
            best_name = name
            best_artifact = {
                "model_name": name,
                "model": mdl,
                "feature_cols": feat_cols,
                "threshold": thr,
                "config": cfg.__dict__,
                "validation_median_lead_time_s": val_m["median_lead_s"],
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_artifact, args.out_dir / "io_model.joblib")
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== HELD-OUT TEST SUMMARY ===")
    for grp in ("baselines", "models"):
        for k, v in results[grp].items():
            tm = v["test"]
            print(
                f"  [{grp[:-1]:8s}] {k:20s} | recall={tm['onset_recall']:.3f} "
                f"| med_lead={tm['median_lead_s']:4.1f}s | FA/hr={tm['fa_per_hour']:.3f} "
                f"(UB95_1s={tm['fa_hr_ub95_one_sided']:.2f}, Garwood={tm['fa_hr_ub95_garwood']:.2f}) "
                f"| PR-AUC={tm['pr_auc'] if tm['pr_auc'] is not None else float('nan'):.3f}"
            )
    print(f"\nSaved best model ({best_name}) -> {args.out_dir / 'io_model.joblib'}")


if __name__ == "__main__":
    main()
