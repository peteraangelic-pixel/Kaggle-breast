"""End-to-end training, validation, and submission generation pipeline.

Privacy-safe by design:
  - No Competition Data is ever uploaded anywhere or sent over the network.
  - Saved outputs are `submission.csv` (required USUBJID,prediction format) and an
    aggregate `cv_summary.csv` (metric values only, no patient-level rows or USUBJIDs).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ID, find_data_root, load_split, validate_train_labels
from .ensemble import (
    assert_valid_submission, blend_domain_preds, compute_oof_blend_from_result,
    default_jobs, make_submission_df, prior_blend_weights,
)
from .features import build_features, select_views
from .metric import harrell_c
from .models import CoxBreslowModel, probit_rank
from .validation import (
    detailed_metrics, make_censoring_simulations, make_folds, run_cross_validation,
    validation_slices,
)


def _features_to_aligned(feat_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in feat_df.columns]
    out = feat_df[use].copy()
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out


def fast_baseline_predictions(
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    views: dict[str, list[str]],
    time: np.ndarray,
    event: np.ndarray,
) -> np.ndarray:
    """Train 5-fold bagged ridge Cox on compact `prior_bio` (takes ~1 second)."""
    cols = views["prior_bio"]
    Xtr = _features_to_aligned(train_feat, cols)
    Xte = _features_to_aligned(test_feat, cols)
    folds = make_folds(time, event, n_splits=5, seeds=(2026, 2027))
    preds = []
    for _, tr_idx, _ in folds:
        m = CoxBreslowModel(l2=0.8).fit(Xtr.iloc[tr_idx], np.asarray(time)[tr_idx], np.asarray(event)[tr_idx])
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)


def run_pipeline(
    data_root: str | Path | None = None,
    out_dir: str | Path = ".",
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    n_splits: int = 5,
    quick: bool = False,
    n_censor_draws: int = 20,
    save_summary_csv: bool = True,
) -> dict:
    """Run complete pipeline and write `out_dir/submission.csv`. Returns summary dict."""
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    root = find_data_root(str(data_root) if data_root is not None else None)
    print(f"[data] root = {root}", flush=True)

    train_b, train_tabs = load_split(root, "train")
    test_b, test_tabs = load_split(root, "test")
    validate_train_labels(train_b)

    sample_path = root / "sample_submission.csv"
    sample_sub = pd.read_csv(sample_path, dtype={ID: str}) if sample_path.exists() else pd.DataFrame({ID: test_b[ID].astype(str)})
    sample_sub[ID] = sample_sub[ID].astype(str)

    print(f"[data] train={train_b.shape}, test={test_b.shape}, sample_submission={sample_sub.shape}", flush=True)
    print(f"[data] train STUDYTYPE counts={train_b['STUDYTYPE'].value_counts().to_dict()}", flush=True)
    print(f"[data] test STUDYTYPE counts={test_b['STUDYTYPE'].value_counts().to_dict()}", flush=True)
    print(f"[data] train PROGRESS rate={train_b['PROGRESS'].mean():.4f}, median PROGRESSDAY={train_b['PROGRESSDAY'].median():.1f}", flush=True)

    # Build features separately for train and test (guarantees zero cross-patient leakage).
    t0 = time.time()
    feat_tr, groups_tr = build_features(train_b, train_tabs)
    feat_te, groups_te = build_features(test_b, test_tabs)
    assert list(feat_tr.columns) == list(feat_te.columns), "Train/test feature columns differ!"
    views = select_views(groups_tr)
    v_sizes = {k: len(v) for k, v in views.items()}
    print(f"[features] {feat_tr.shape[1]-1} numeric features, view sizes={v_sizes} in {time.time()-t0:.1f}s", flush=True)

    t_from_landmark = (train_b["PROGRESSDAY"].to_numpy(dtype=float) - 99.0)
    t_from_landmark = np.maximum(t_from_landmark, 1.0)
    event = train_b["PROGRESS"].to_numpy(dtype=int)
    train_st = train_b["STUDYTYPE"].to_numpy()
    test_st = test_b["STUDYTYPE"].to_numpy()

    # Write immediate fallback submission from IDs (0.5 risk for everyone -> ties=0.5 C if ever used).
    fallback_sub = pd.DataFrame({ID: sample_sub[ID].values, "prediction": np.full(len(sample_sub), 0.5, dtype=float)})
    fallback_sub.to_csv(out_dir / "submission.csv", index=False)

    # Stage 1: fast strong baseline (real model submission saved immediately)
    p_base = fast_baseline_predictions(feat_tr, feat_te, views, t_from_landmark, event)
    base_oof = np.zeros(len(train_b), dtype=float)
    # Quick OOF for reporting baseline
    for _, tri, vai in make_folds(t_from_landmark, event, n_splits=5, seeds=(2026,)):
        cols = views["prior_bio"]
        m = CoxBreslowModel(l2=0.8).fit(feat_tr.iloc[tri][cols], t_from_landmark[tri], event[tri])
        base_oof[vai] = m.predict(feat_tr.iloc[vai][cols])
    print(f"[baseline] prior_bio Cox OOF C={harrell_c(t_from_landmark, event, base_oof):.4f}", flush=True)
    early_sub = make_submission_df(test_b[ID], p_base, sample_sub)
    assert_valid_submission(early_sub, sample_sub)
    early_sub.to_csv(out_dir / "submission.csv", index=False)

    # Slices & simulated trial censoring
    slices = validation_slices(train_b, train_tabs)
    print("[slices] sizes/events:", {
        k: (int(m.sum()), int(event[m].sum())) for k, m in slices.items()
    }, flush=True)
    sim_draws = make_censoring_simulations(t_from_landmark, event, n_draws=max(1, n_censor_draws))

    # Main cross-validation (collects OOF and fold-bagged test predictions for all jobs)
    jobs = default_jobs(quick=quick)
    cv_res = run_cross_validation(
        train_feat=feat_tr,
        test_feat=feat_te,
        views=views,
        time=t_from_landmark,
        event=event,
        base=train_b,
        slices=slices,
        jobs=jobs,
        n_splits=n_splits,
        seeds=tuple(seeds),
        n_censor_draws=n_censor_draws,
        verbose=True,
    )

    # Detailed summary table (aggregate numbers only -> safe to print/save).
    rows = []
    for job in jobs:
        m = detailed_metrics(
            cv_res.oof[job.name], t_from_landmark, event, slices, sim_draws,
            per_seed_oof=cv_res.per_seed_oof.get(job.name),
        )
        m["job"] = job.name
        m["view"] = job.view
        m["train_subset"] = job.train_subset
        m["fit_seconds"] = round(cv_res.fit_seconds[job.name], 1)
        rows.append(m)

    prior_trial_w, prior_reg_w = prior_blend_weights(list(cv_res.oof.keys()))

    # OOF of each domain's blend on relevant metrics:
    train_st_arr = train_b["STUDYTYPE"].to_numpy()
    oof_blend_trl = compute_oof_blend_from_result(
        cv_res.per_seed_oof, cv_res.oof, train_st_arr, prior_trial_w, prior_trial_w
    )
    oof_blend_reg = compute_oof_blend_from_result(
        cv_res.per_seed_oof, cv_res.oof, train_st_arr, prior_reg_w, prior_reg_w
    )

    def blend_metric_row(label: str, arr: np.ndarray) -> dict:
        d = detailed_metrics(arr, t_from_landmark, event, slices, sim_draws)
        # Score trial blend on pseudo_trial and simcens; registry blend on all
        d["job"] = label
        d["view"] = "BLEND"
        d["train_subset"] = "-"
        d["fit_seconds"] = 0.0
        return d

    rows.append(blend_metric_row("BLEND_TRIAL_WEIGHTS (OOF reg)", oof_blend_trl))
    rows.append(blend_metric_row("BLEND_REG_WEIGHTS (OOF reg)", oof_blend_reg))

    summary_df = pd.DataFrame(rows)
    col_order = [
        "job", "view", "train_subset", "c_all", "c_seed_sd", "c_pseudo_trial",
        "c_complete_5tabs", "c_no_vs_after_63", "c_simcens", "fit_seconds",
    ]
    col_order = [c for c in col_order if c in summary_df.columns]
    summary_df = summary_df[col_order]
    print("\n[CV Summary]\n" + summary_df.to_string(index=False, float_format=lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)), flush=True)
    if save_summary_csv:
        summary_df.to_csv(out_dir / "cv_summary.csv", index=False)

    # Test predictions per domain via domain-specific blend of fold-bagged model predictions
    test_blend_scores = blend_domain_preds(
        cv_res.test_pred, test_st, prior_trial_w, prior_reg_w, probit=True
    )
    final_sub = make_submission_df(test_b[ID], test_blend_scores, sample_sub)
    assert_valid_submission(final_sub, sample_sub)
    final_sub.to_csv(out_dir / "submission.csv", index=False)

    # Keep baseline submission on disk ONLY during local experiments (save_summary_csv=True),
    # so on Kaggle (/kaggle/working) submission.csv is the ONLY output file.
    if save_summary_csv:
        pd.DataFrame({ID: test_b[ID].values, "prediction": p_base}).to_csv(out_dir / "baseline_priorsub.csv", index=False)

    print(f"[done] submission written ({len(final_sub)} rows, STUDYTYPE mix={pd.Series(test_st).value_counts().to_dict()}) in {time.time()-t_start:.1f}s", flush=True)
    print(f"[done] prior trial weights={prior_trial_w}", flush=True)
    print(f"[done] prior registry weights={prior_reg_w}", flush=True)

    return {
        "summary_df": summary_df,
        "oof": cv_res.oof,
        "test_pred": cv_res.test_pred,
        "oof_blend_trial": oof_blend_trl,
        "oof_blend_reg": oof_blend_reg,
        "trial_weights": prior_trial_w,
        "reg_weights": prior_reg_w,
        "views": views,
        "slices": slices,
        "sim_draws": sim_draws,
        "time": t_from_landmark,
        "event": event,
        "feat_train_shape": feat_tr.shape,
        "elapsed_sec": time.time() - t_start,
    }
