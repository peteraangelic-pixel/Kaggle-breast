"""Model zoo, domain-specific blend policies, and submission format helpers.

Key structural idea:
  The metric is 0.5*C(STUDYTYPE=1) + 0.5*C(STUDYTYPE=2), i.e. Harrell's C computed
  SEPARATELY inside clinical trials and inside routine-care registries. Ranking never
  compares a trial patient to a registry patient.
  Therefore:
    - Rows with STUDYTYPE == 1 get predictions from models using ONLY biology / prior
      cancer care / ECOG / QoL / physiologically cleaned VS & ECG summaries
      (views `prior_bio`, `clinical`, `core`, plus models trained on `pseudo_trial`
      eligibility-matched registry subset). ZERO visit-count and ZERO SAE/MH/CM code flags.
    - Rows with STUDYTYPE == 2 get predictions from a blend that ALSO includes `reg_full`
      models (which use visit schedule and aggregate SAE/MH/CM burden features) that are
      helpful when both train and target are routine-care registries.
  All blending uses probit-transformed ranks computed inside each STUDYTYPE group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ID
from .models import (
    CatAFTModel, CatCoxModel, CoxBreslowModel, HorizonCatModel, HorizonETModel,
    MartingaleETModel, XGBAFTModel, XGBCoxModel, blend_within_groups, probit_rank, rank01,
)
from .validation import ModelJob


def default_jobs(quick: bool = False) -> list[ModelJob]:
    """Create ensemble jobs.

    `quick=True` reduces iterations/seeds for fast local smoke tests.
    """
    it_cox_tree = 160 if quick else 360
    rounds_xgb = 150 if quick else 350
    it_cb_cat = 120 if quick else 360
    it_cb_hor = 70 if quick else 220
    n_et = 150 if quick else 450

    jobs = [
        # --- Cox proportional hazards with L2 (Breslow ties), fold-local imputation/scaling ---
        ModelJob("cox_pb", "prior_bio", lambda s: CoxBreslowModel(l2=0.5), "all"),
        ModelJob("cox_clin", "clinical", lambda s: CoxBreslowModel(l2=1.0), "all"),
        ModelJob("cox_core", "core", lambda s: CoxBreslowModel(l2=1.4), "all"),
        ModelJob("cox_clin_hl2", "clinical", lambda s: CoxBreslowModel(l2=3.0), "all"),

        # --- XGBoost Cox (depth 2, strong regularization; 'clinical_small' analog) ---
        ModelJob("xgb_cox_clin", "clinical", lambda s: XGBCoxModel(
            params={"max_depth": 2, "eta": 0.025, "min_child_weight": 8.0, "reg_lambda": 8.0},
            rounds=rounds_xgb, seed=s), "all"),
        ModelJob("xgb_cox_pb", "prior_bio", lambda s: XGBCoxModel(
            params={"max_depth": 2, "eta": 0.025, "min_child_weight": 12.0, "reg_lambda": 10.0},
            rounds=rounds_xgb, seed=s), "all"),

        # --- XGBoost AFT (log-logistic heavy-tailed accelerated failure time) ---
        ModelJob("xgb_aft_pb", "prior_bio", lambda s: XGBAFTModel(
            params={"max_depth": 2, "eta": 0.025, "min_child_weight": 10.0, "reg_lambda": 8.0},
            rounds=rounds_xgb, seed=s), "all"),

        # --- CatBoost Cox on clean clinical features (Roman's strong 'CB clin' component) ---
        ModelJob("cat_cox_clin", "clinical", lambda s: CatCoxModel(
            iterations=it_cb_cat, depth=4, lr=0.035, l2=12.0, seed=s), "all"),

        # --- CatBoost AFT on richer cleaned view ('core' = clinical + cleaned VS + ECG) ---
        ModelJob("cat_aft_core", "core", lambda s: CatAFTModel(
            dist="Normal", iterations=it_cb_cat, depth=4, lr=0.04, l2=8.0, seed=s), "all"),

        # --- IPCW horizons on clean clinical (Roman's top-weighted trial family 'Hor clin') ---
        ModelJob("hor_clin", "clinical", lambda s: HorizonCatModel(
            horizons=(150, 300, 540), iterations=it_cb_hor, depth=4, lr=0.035, l2=12.0, seed=s), "all"),
        ModelJob("hor_core", "core", lambda s: HorizonCatModel(
            horizons=(150, 300, 540), iterations=it_cb_hor, depth=4, lr=0.035, l2=12.0, seed=s), "all"),

        # --- ExtraTrees on martingale residuals (diverse bagging, smooth ranking) ---
        ModelJob("etm_pb", "prior_bio", lambda s: MartingaleETModel(
            n_estimators=n_et, min_samples_leaf=25, max_features=0.35, seed=s), "all"),
        ModelJob("etm_core", "core", lambda s: MartingaleETModel(
            n_estimators=n_et, min_samples_leaf=25, max_features=0.25, seed=s), "all"),

        # --- Eligibility-matched training subset ('pseudo_trial') models for trial half ---
        ModelJob("cox_clin_pt", "clinical", lambda s: CoxBreslowModel(l2=1.5), "pseudo_trial"),
        ModelJob("hor_clin_pt", "clinical", lambda s: HorizonCatModel(
            horizons=(150, 300, 540), iterations=it_cb_hor, depth=3, lr=0.03, l2=15.0, seed=s), "pseudo_trial"),

        # --- Registry-specific jobs using schedule & burden ('reg_full') for STUDYTYPE==2 half ---
        ModelJob("xgb_cox_reg", "reg_full", lambda s: XGBCoxModel(
            params={"max_depth": 2, "eta": 0.025, "min_child_weight": 8.0, "reg_lambda": 8.0},
            rounds=rounds_xgb, seed=s), "all"),
        ModelJob("cat_cox_reg", "reg_full", lambda s: CatCoxModel(
            iterations=it_cb_cat, depth=4, lr=0.035, l2=12.0, seed=s), "all"),
        ModelJob("hor_reg", "reg_full", lambda s: HorizonCatModel(
            horizons=(150, 300, 540), iterations=it_cb_hor, depth=4, lr=0.035, l2=12.0, seed=s), "all"),
    ]
    return jobs


def prior_blend_weights(job_names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Conservative prior weights (NOT fit to OOF -> honest CV estimate of the blend)."""
    present = set(job_names)
    # Trial half: clean views only (zero schedule, zero SAE flags). Mix of Cox linear additive,
    # clinical CatBoost Cox, IPCW horizons on clinical/core, XGB-Cox small depth-2 on clinical,
    # AFT/tree diversity on prior_bio, and modest weight on eligibility-matched subset models.
    trial_raw = {
        "cox_pb": 0.09,
        "cox_clin": 0.10,
        "cox_core": 0.08,
        "cox_clin_hl2": 0.06,
        "xgb_cox_clin": 0.14,
        "xgb_cox_pb": 0.09,
        "xgb_aft_pb": 0.06,
        "cat_cox_clin": 0.10,
        "hor_clin": 0.10,
        "etm_pb": 0.04,
        "cox_clin_pt": 0.03,
        "cat_aft_core": 0.03,
        # Deliberately near-zero (0) for models most tied to visit density until CV proves otherwise:
        "hor_core": 0.0,
        "etm_core": 0.0,
        "hor_clin_pt": 0.0,
    }
    # Registry half: includes visit schedule & burden models plus clean clinical/prior models.
    reg_raw = {
        "cox_clin": 0.10,
        "cox_core": 0.08,
        "cox_pb": 0.06,
        "xgb_cox_reg": 0.12,
        "xgb_cox_clin": 0.08,
        "cat_cox_reg": 0.12,
        "cat_cox_clin": 0.08,
        "hor_reg": 0.14,
        "hor_core": 0.08,
        "hor_clin": 0.04,
        "etm_core": 0.05,
        "cat_aft_core": 0.05,
    }
    def _clean(raw: dict[str, float]) -> dict[str, float]:
        d = {k: float(v) for k, v in raw.items() if k in present and v != 0}
        s = sum(d.values()) or 1.0
        return {k: v / s for k, v in d.items()}

    return _clean(trial_raw), _clean(reg_raw)


def blend_domain_preds(
    pred_dict: dict[str, np.ndarray],
    study_type: np.ndarray,
    trial_weights: dict[str, float],
    reg_weights: dict[str, float],
    probit: bool = True,
) -> np.ndarray:
    """Assign STUDYTYPE==1 blend to trial rows and STUDYTYPE==2 blend to registry rows.

    Each component blend ranks ONLY within its target STUDYTYPE group, which matches
    the official metric's separation (trial pairs never mix with registry pairs).
    """
    st = np.asarray(study_type).ravel()
    out = np.zeros(len(st), dtype=float)

    m_t = st == 1
    if np.any(m_t):
        # Restrict inputs to trial rows and compute ranks among trial rows only!
        preds_t = {k: np.asarray(v)[m_t] for k, v in pred_dict.items() if k in trial_weights}
        out[m_t] = blend_within_groups(preds_t, trial_weights, st[m_t], probit=probit)

    m_r = st == 2
    if np.any(m_r):
        preds_r = {k: np.asarray(v)[m_r] for k, v in pred_dict.items() if k in reg_weights}
        out[m_r] = blend_within_groups(preds_r, reg_weights, st[m_r], probit=probit)

    if not (np.any(m_t) or np.any(m_r)):
        # Fallback for non-{1,2} synthetic label values: rank overall.
        out = blend_within_groups(pred_dict, {k: 1.0 for k in pred_dict}, st, probit=probit)
    return out


def compute_oof_blend_from_result(
    per_seed_oof: dict[str, dict[int, np.ndarray]],
    oof_mean: dict[str, np.ndarray],
    study_type: np.ndarray,
    trial_weights: dict[str, float],
    reg_weights: dict[str, float],
) -> np.ndarray:
    """Domain blend of OOF: average per-seed domain blends (unbiased OOF per seed) + mean-OOF blend."""
    st = np.asarray(study_type)
    seeds_all = sorted({s for d in per_seed_oof.values() for s in d})
    seed_blends = []
    for s in seeds_all:
        ps = {k: per_seed_oof[k][s] for k in per_seed_oof if s in per_seed_oof[k]}
        if all(k in ps for k in trial_weights) and all(k in ps for k in reg_weights):
            seed_blends.append(blend_domain_preds(ps, st, trial_weights, reg_weights))
    if seed_blends:
        b_seeds = np.mean(seed_blends, axis=0)
        b_mean = blend_domain_preds(oof_mean, st, trial_weights, reg_weights)
        # Average both flavours via probit rank for smoothness:
        return 0.5 * probit_rank(b_seeds) + 0.5 * probit_rank(b_mean)
    return blend_domain_preds(oof_mean, st, trial_weights, reg_weights)


def make_submission_df(
    test_ids: pd.Series | np.ndarray,
    raw_scores: np.ndarray,
    sample_sub: pd.DataFrame,
) -> pd.DataFrame:
    """Return DataFrame [USUBJID, prediction] matching sample_sub IDs and order exactly."""
    ss_ids = sample_sub[ID].astype(str).values
    pred_by_id = pd.Series(np.asarray(raw_scores, dtype=float), index=pd.Series(test_ids).astype(str).values)
    aligned = pred_by_id.reindex(ss_ids).to_numpy(dtype=float)
    finite_vals = aligned[np.isfinite(aligned)]
    fill_val = float(np.median(finite_vals)) if finite_vals.size else 0.5
    aligned = np.where(np.isfinite(aligned), aligned, fill_val)
    return pd.DataFrame({ID: ss_ids, "prediction": aligned})


def assert_valid_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame, is_placeholder_6: bool | None = None) -> None:
    assert list(sub.columns) == [ID, "prediction"], f"Wrong submission columns: {list(sub.columns)}"
    assert len(sub) == len(sample_sub), f"Length {len(sub)} != sample_submission length {len(sample_sub)}"
    assert sub[ID].is_unique, "Duplicate USUBJID in submission!"
    assert (sub[ID].values == sample_sub[ID].astype(str).values).all(), "USUBJID order mismatch with sample_submission!"
    vals = sub["prediction"].to_numpy(dtype=float)
    assert np.isfinite(vals).all(), "Non-finite values in prediction column!"
    # Header-free format check is done by caller via to_csv(index=False).
