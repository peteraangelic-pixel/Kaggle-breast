"""Cross-validation harness, shift-aware validation slices, and censoring simulation.

Why three layers of validation?
  - Overall registry 5-fold OOF measures discrimination on STUDYTYPE=2 patients.
  - Eligibility/completeness slices (`pseudo_trial`, `complete_5tabs`, `no_vs_after_63`)
    approximate parts of trial cohort behaviour, though labels still come from registry.
  - `trial_censor_sim` Monte-Carlo simulates heavy "first follow-up" censoring on held-out
    registry patients (many censored before day ~450 post-landmark) to test whether a
    model's ranking survives the severe censoring seen on the hidden STUDYTYPE=1 half.

All slice masks and simulated censoring vectors are FIXED before training and shared by
every candidate model, so paired model comparisons are strictly apples-to-apples.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import ID
from .metric import harrell_c
from .models import probit_rank


def make_folds(time: np.ndarray, event: np.ndarray, n_splits: int = 5,
               seeds: tuple[int, ...] = (2026, 2027, 2028)) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """List of (seed, train_idx, valid_idx). Stratify by event x quartile of time."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    qs = np.quantile(t, [0.25, 0.5, 0.75])
    tq = np.digitize(t, qs, right=False)
    strat = e * 4 + tq
    # Merge tiny strata into event-only stratum to avoid StratifiedKFold warnings.
    vals, cnts = np.unique(strat, return_counts=True)
    rare = set(vals[cnts < n_splits].tolist())
    strat_safe = np.array([s if s not in rare else (100 + int(ee)) for s, ee in zip(strat, e)])
    vals2, cnts2 = np.unique(strat_safe, return_counts=True)
    if (cnts2 < n_splits).any():
        strat_safe = e

    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    for s in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(s))
        for tr, va in skf.split(np.zeros(len(e)), strat_safe):
            out.append((int(s), tr, va))
    return out


def validation_slices(
    base: pd.DataFrame,
    tabs: dict[str, pd.DataFrame],
) -> dict[str, np.ndarray]:
    """Boolean masks over `base` row positions (0..len(base)-1)."""
    n = len(base)
    slices: dict[str, np.ndarray] = {"all": np.ones(n, dtype=bool)}

    # ECOG baseline: earliest record on days <= 14 (prefer day <= 0, then smallest day), fallback earliest <= 99.
    ec = tabs.get("ECOG", pd.DataFrame(columns=[ID, "ECOGDAY", "ECOG"])).copy()
    ecog_bsl_val = pd.Series(np.nan, index=base[ID].values)
    if not ec.empty and "ECOG" in ec.columns:
        ec[ID] = ec[ID].astype(str)
        ec["_day"] = pd.to_numeric(ec.get("ECOGDAY", np.nan), errors="coerce")
        ec["_val"] = pd.to_numeric(ec["ECOG"], errors="coerce")
        ec = ec.dropna(subset=["_day", "_val"])
        ec = ec[ec["_day"] <= 99]
        if not ec.empty:
            early = ec[ec["_day"] <= 14].copy()
            use = early if not early.empty else ec
            use = use.copy()
            use["_prio"] = np.where(use["_day"] <= 0, -use["_day"], 10000.0 + use["_day"])
            use = use.sort_values([ID, "_prio"], kind="mergesort")
            first_by_id = use.groupby(ID)["_val"].first()
            ecog_bsl_val = first_by_id.reindex(base[ID].astype(str).values)
            ecog_bsl_val.index = base.index
    ecog_arr = ecog_bsl_val.to_numpy(dtype=float)

    age = pd.to_numeric(base.get("AGEGROUP", pd.Series(np.nan, index=base.index)), errors="coerce").to_numpy(dtype=float)
    rec1 = pd.to_numeric(base.get("RECSTATUS1", pd.Series(np.nan, index=base.index)), errors="coerce").to_numpy(dtype=float)
    meta = pd.to_numeric(base.get("META", pd.Series(np.nan, index=base.index)), errors="coerce").to_numpy(dtype=float)

    # No prior chemo-like regimen (PTMEDNAM in {5, 6}) in advanced/metastatic setting (PTMEDSET == 3).
    pm = tabs.get("PriorMED", pd.DataFrame())
    chemo_met_ids: set[str] = set()
    if not pm.empty and {"PTMEDNAM", "PTMEDSET"}.issubset(pm.columns):
        pm_cls = pd.to_numeric(pm["PTMEDNAM"], errors="coerce")
        pm_set = pd.to_numeric(pm["PTMEDSET"], errors="coerce")
        bad = pm_cls.isin([5, 6]) & (pm_set == 3)
        chemo_met_ids = set(pm.loc[bad, ID].astype(str))

    pseudo = (
        (np.isnan(ecog_arr) | (ecog_arr <= 1))
        & ((rec1 != 1))  # note: NaN != 1 evaluates True (excludes only RECSTATUS1 == 1 subgroup)
        & (meta == 1)
        & (age <= 4)
        & (~base[ID].astype(str).isin(chemo_met_ids).to_numpy())
    )
    slices["pseudo_trial"] = pseudo

    # complete_5tabs: >=1 record on days <= 99 in each of VS, ECOG, ECG, QS1, QS2
    tabs_ok = np.ones(n, dtype=bool)
    days_map = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
    for tname, dcol in days_map.items():
        t = tabs.get(tname, pd.DataFrame())
        ids_with = set()
        if not t.empty and dcol in t.columns:
            d = pd.to_numeric(t[dcol], errors="coerce")
            ids_with = set(t.loc[d <= 99, ID].astype(str))
        tabs_ok &= base[ID].astype(str).isin(ids_with).to_numpy()
    slices["complete_5tabs"] = tabs_ok

    # Short charts with no VS filled measurement after day 63 (Georgy/Roman benchmark, ~128 charts).
    vs = tabs.get("VS", pd.DataFrame())
    vs_after63 = np.zeros(n, dtype=bool)
    if not vs.empty and "VSTESTDAY" in vs.columns:
        vd = pd.to_numeric(vs["VSTESTDAY"], errors="coerce")
        # Consider charts with any VS measurement in window [0, 99]? Georgy's rule: "no filled measurements after day 63"
        # measured across post-baseline filled observations. Compute strictly by VSTESTDAY > 63:
        ids_late = set(vs.loc[(vd > 63) & (vd <= 99), ID].astype(str))
        vs_after63 = base[ID].astype(str).isin(ids_late).to_numpy()
    slices["no_vs_after_63"] = ~vs_after63

    # High vs low visit density quartiles (context check)
    vs = tabs.get("VS", pd.DataFrame())
    if not vs.empty and "VSTESTDAY" in vs.columns:
        vd = pd.to_numeric(vs["VSTESTDAY"], errors="coerce")
        nvis = vs.loc[vd <= 99].groupby(vs[ID].astype(str)).size().reindex(base[ID].astype(str).values).fillna(0).to_numpy(dtype=float)
        q75 = np.quantile(nvis, 0.75)
        slices["high_visit_q4"] = nvis >= max(q75, 1)

    return slices


def make_censoring_simulations(
    time: np.ndarray,
    event: np.ndarray,
    n_draws: int = 20,
    censor_prob_early: float = 0.45,
    seed: int = 991,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Monte-Carlo right-censoring with heavy censoring at first follow-up window.

    For each draw and each patient independently of covariates (exogenous censoring),
    with probability `censor_prob_early` draw a censoring day from Uniform(100, 450)
    after landmark; otherwise draw from Uniform(600, 2400). Observed outcome becomes
    min(observed time, simulated censoring time) and event indicator is adjusted.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    draws = []
    for _ in range(n_draws):
        early = rng.random(len(t)) < censor_prob_early
        c_days = np.where(early, rng.uniform(100, 450, len(t)), rng.uniform(600, 2400, len(t)))
        obs_t = np.minimum(t, c_days)
        obs_e = ((e == 1) & (t <= c_days)).astype(int)
        draws.append((obs_t, obs_e))
    return draws


@dataclass
class ModelJob:
    name: str
    view: str                        # key in `views` dict -> list of feature columns
    make: Callable[[int], object]    # seed -> fitted-compatible estimator (fit(X, t, e), predict(X))
    train_subset: str = "all"        # key in slices (training filter; predictions always on all val/test)


@dataclass
class CVResult:
    oof: dict[str, np.ndarray] = field(default_factory=dict)
    test_pred: dict[str, np.ndarray] = field(default_factory=dict)
    per_seed_oof: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    fit_seconds: dict[str, float] = field(default_factory=dict)


def _aligned_slice(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    have = [c for c in cols if c in df.columns]
    out = df.loc[:, have].copy()
    missing = [c for c in cols if c not in out.columns]
    for c in missing:
        out[c] = np.nan
    return out


def run_cross_validation(
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    views: dict[str, list[str]],
    time: np.ndarray,           # duration AFTER day-99 landmark (PROGRESSDAY - 99), > 0
    event: np.ndarray,
    base: pd.DataFrame,
    slices: dict[str, np.ndarray],
    jobs: list[ModelJob],
    n_splits: int = 5,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    n_censor_draws: int = 20,
    verbose: bool = True,
) -> CVResult:
    """Train each job on CV folds; collect bagged OOF and fold-bagged test predictions."""
    folds = make_folds(time, event, n_splits=n_splits, seeds=seeds)
    seeds_unique = list(seeds)
    n_tr = len(train_feat)
    n_te = len(test_feat)
    res = CVResult()

    sim_draws = make_censoring_simulations(time, event, n_draws=max(1, n_censor_draws))

    for job in jobs:
        t0 = _time.time()
        view_cols = views[job.view]
        Xtr_df = _aligned_slice(train_feat, view_cols)
        Xte_df = _aligned_slice(test_feat, view_cols)

        oof_per_seed: dict[int, np.ndarray] = {
            s: np.full(n_tr, np.nan, dtype=float) for s in seeds_unique
        }
        test_accum_by_seed: dict[int, list[np.ndarray]] = {s: [] for s in seeds_unique}

        for si, (s, tr_idx, va_idx) in enumerate(folds):
            # Subset selection applies ONLY to model training rows of this fold.
            sub_mask = slices.get(job.train_subset, np.ones(n_tr, dtype=bool))
            tr_fit = tr_idx[sub_mask[tr_idx]]

            model = job.make(int(s) * 1000 + (si % n_splits))
            model.fit(Xtr_df.iloc[tr_fit], np.asarray(time)[tr_fit], np.asarray(event)[tr_fit])
            oof_per_seed[s][va_idx] = np.asarray(model.predict(Xtr_df.iloc[va_idx]), dtype=float)
            test_accum_by_seed[s].append(np.asarray(model.predict(Xte_df), dtype=float))

        # Per-seed bagged test prediction (average fold models inside each seed)
        test_seed_preds: dict[int, np.ndarray] = {}
        oof_seed_processed: dict[int, np.ndarray] = {}
        for s in seeds_unique:
            mat = np.vstack(test_accum_by_seed[s])  # (n_splits, n_test)
            test_seed_preds[s] = mat.mean(axis=0)
            oof_seed_processed[s] = oof_per_seed[s]

        # Average across seeds in probability-like rank space for OOF? For fair scoring of each seed
        # separately use raw OOF per seed; for blended OOF use average of per-seed probit ranks (and
        # also report raw averaged OOF which for linear/Cox is natural). Store raw mean OOF for
        # simplicity of linear blending via probit-rank later, plus keep per-seed OOF.
        oof_mean = np.mean([oof_seed_processed[s] for s in seeds_unique], axis=0)
        test_mean = np.mean([test_seed_preds[s] for s in seeds_unique], axis=0)

        res.oof[job.name] = oof_mean
        res.test_pred[job.name] = test_mean
        res.per_seed_oof[job.name] = oof_seed_processed
        res.fit_seconds[job.name] = _time.time() - t0

        if verbose:
            scores_str = summarize_scores(
                oof_mean, time, event, slices, sim_draws, train_subset_mask=slices.get(job.train_subset)
            )
            print(f"[CV] {job.name:28s} ({_time.time()-t0:6.1f}s) -> {scores_str}", flush=True)

    return res


def summarize_scores(
    oof: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    slices: dict[str, np.ndarray],
    sim_draws: list[tuple[np.ndarray, np.ndarray]],
    train_subset_mask: np.ndarray | None = None,
) -> str:
    m_all = slices.get("all", np.ones(len(time), dtype=bool))
    # Evaluate OOF overall and on slices. Note: OOF predictions on pseudo_trial include fold models
    # that saw other pseudo_trial patients in training — which is exactly valid OOF evaluation.
    c_all = harrell_c(time[m_all], event[m_all], oof[m_all])
    c_pt = np.nan
    if "pseudo_trial" in slices and slices["pseudo_trial"].sum() >= 30:
        m = slices["pseudo_trial"]
        c_pt = harrell_c(np.asarray(time)[m], np.asarray(event)[m], oof[m])
    c_c5 = np.nan
    if "complete_5tabs" in slices and slices["complete_5tabs"].sum() >= 30:
        m = slices["complete_5tabs"]
        c_c5 = harrell_c(np.asarray(time)[m], np.asarray(event)[m], oof[m])
    c_sim = float(np.mean([
        harrell_c(st, se, oof) for (st, se) in sim_draws
    ])) if sim_draws else np.nan
    return (
        f"C={c_all:.4f} | p_trial={c_pt:.4f} | 5tabs={c_c5:.4f} | simCens={c_sim:.4f}"
    )


def detailed_metrics(
    oof: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    slices: dict[str, np.ndarray],
    sim_draws: list[tuple[np.ndarray, np.ndarray]],
    per_seed_oof: dict[int, np.ndarray] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    for name in ("all", "pseudo_trial", "complete_5tabs", "no_vs_after_63"):
        m = slices.get(name)
        if m is not None and m.sum() >= 30 and e[m].sum() >= 10:
            out[f"c_{name}"] = harrell_c(t[m], e[m], oof[m])
            out[f"n_{name}"] = float(m.sum())
    out["c_simcens"] = float(np.mean([harrell_c(st, se, oof) for (st, se) in sim_draws])) if sim_draws else np.nan
    if per_seed_oof:
        c_seeds = []
        for _, arr in sorted(per_seed_oof.items()):
            # Evaluate each seed's OOF independently (standard repeated CV reporting).
            m = slices.get("all", np.ones(len(t), dtype=bool))
            c_seeds.append(harrell_c(t[m], e[m], arr[m]))
        out["c_seed_mean"] = float(np.mean(c_seeds))
        out["c_seed_sd"] = float(np.std(c_seeds, ddof=1)) if len(c_seeds) > 1 else 0.0
    return out


def blend_oof_and_test(
    res: CVResult,
    weights: dict[str, float],
    train_study_type: np.ndarray,
    test_study_type: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute probit-rank blend OOF and test using given job weights.

    `train_study_type` here is used only for optional grouping; for registry training it is all 2.
    """
    from .models import blend_within_groups

    names_w = {k: v for k, v in weights.items() if k in res.oof}
    wsum = sum(abs(v) for v in names_w.values()) or 1.0
    names_w = {k: v / wsum for k, v in names_w.items()}

    # Blend per seed for OOF to avoid cross-seed scale distortions, then average OOF across seeds.
    # Simpler & equivalent for rankings: compute probit-rank of blended per-seed OOF? Standard approach:
    # average probit-rank of each job's OOF (over all patients), since metric ranks within domain.
    train_st = np.asarray(train_study_type)
    test_st = np.asarray(test_study_type)

    # Per-seed ensemble OOF averaging: build ensemble OOF for each seed if available, else from oof_mean.
    seeds_set: set[int] = set()
    for k in names_w:
        seeds_set |= set(res.per_seed_oof.get(k, {}).keys())
    if seeds_set:
        oof_seeds = []
        for s in sorted(seeds_set):
            preds_s = {k: res.per_seed_oof[k][s] for k in names_w if k in res.per_seed_oof}
            if len(preds_s) == len(names_w):
                oof_seeds.append(blend_within_groups(preds_s, names_w, train_st))
        oof_blend = np.mean(oof_seeds, axis=0) if oof_seeds else np.zeros(len(train_st))
    else:
        oof_blend = blend_within_groups(res.oof, names_w, train_st)

    test_blend = blend_within_groups(res.test_pred, names_w, test_st)
    return oof_blend, test_blend
