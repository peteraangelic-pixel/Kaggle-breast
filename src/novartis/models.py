"""Survival models and preprocessing using ONLY offline-Kaggle-safe libraries.

Requires at runtime only: numpy, scipy, scikit-learn, xgboost, catboost.
(NO lifelines and NO scikit-survival dependency in the submission notebook —
 lifelines is used only in local tests to verify our Harrell C and Cox implementations.)

Prediction convention for every model's `predict(X)`:
    HIGHER return value = HIGHER risk of earlier progression (shorter PROGRESSDAY).
"""
from __future__ import annotations

import math
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata

from .metric import harrell_c

N_THREADS = max(1, min(4, os.cpu_count() or 2))


# ----------------------------------------------------------------------
# Ranking helpers for rank/probit blending (done inside STUDYTYPE groups)
# ----------------------------------------------------------------------
def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x.copy()
    return rankdata(x, method="average") / (len(x) + 1.0)


def probit_rank(x: np.ndarray) -> np.ndarray:
    r = rank01(x)
    return norm.ppf(np.clip(r, 1e-4, 1 - 1e-4))


def blend_within_groups(
    preds: dict[str, np.ndarray],
    weights: dict[str, float],
    study_type: np.ndarray,
    probit: bool = True,
) -> np.ndarray:
    """Weighted blend of rank-normalized predictions computed SEPARATELY in each STUDYTYPE."""
    st = np.asarray(study_type)
    total = np.zeros(len(st), dtype=float)
    used = [k for k, w in weights.items() if w != 0 and k in preds]
    if not used:
        raise ValueError("blend weights selected no available predictions")
    for s in np.unique(st):
        m = st == s
        acc = np.zeros(int(m.sum()), dtype=float)
        wsum = 0.0
        for k in used:
            w = float(weights[k])
            v = probit_rank(preds[k][m]) if probit else rank01(preds[k][m])
            acc += w * v
            wsum += abs(w)
        total[m] = acc / max(wsum, 1e-12)
    return total


# ----------------------------------------------------------------------
# Tabular preprocessing fitted strictly on training fold
# ----------------------------------------------------------------------
@dataclass
class TabularPrep:
    impute_median: bool = True
    standardize: bool = True
    winsor: bool = True
    q_lo: float = 0.01
    q_hi: float = 0.99
    min_nonnull: int = 15
    min_nonzero: int = 5
    min_unique: int = 2
    miss_ind_thresh: float | None = None  # e.g. 0.15 adds binary missing flags on columns with >=15% NaN

    keep_cols_: list[Any] = field(default_factory=list, init=False)
    medians_: np.ndarray | None = field(default=None, init=False)
    mean_: np.ndarray | None = field(default=None, init=False)
    scale_: np.ndarray | None = field(default=None, init=False)
    qlo_vals_: np.ndarray | None = field(default=None, init=False)
    qhi_vals_: np.ndarray | None = field(default=None, init=False)
    clip_ok_: np.ndarray | None = field(default=None, init=False)
    miss_cols_idx_: np.ndarray = field(default_factory=lambda: np.array([], dtype=int), init=False)

    def _matrix(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, list[Any]]:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64), list(X.columns)
        arr = np.asarray(X, dtype=np.float64)
        return arr, list(range(arr.shape[1]))

    def fit(self, X: pd.DataFrame | np.ndarray) -> "TabularPrep":
        arr, names = self._matrix(X)
        n = arr.shape[0]
        keep_idx: list[int] = []
        keep_names: list[Any] = []
        for j, cname in enumerate(names):
            col = arr[:, j]
            nn = np.isfinite(col)
            cnt_nn = int(nn.sum())
            if cnt_nn < min(self.min_nonnull, max(2, int(0.05 * n))):
                continue
            vals = col[nn]
            nz = int((np.abs(vals) > 1e-12).sum())
            if nz < self.min_nonzero and (cnt_nn - nz) >= self.min_nonzero:
                # require both some nonzero and some zeros for pure indicator columns
                if len(np.unique(vals)) < self.min_unique:
                    continue
            uq = np.unique(vals)
            if uq.size < self.min_unique:
                continue
            # Column must have meaningful variance relative to constant fill
            if float(np.std(vals)) < 1e-10:
                continue
            keep_idx.append(j)
            keep_names.append(cname)

        self.keep_cols_ = keep_names
        self._keep_idx = np.array(keep_idx, dtype=int)
        K = arr[:, self._keep_idx] if len(keep_idx) else np.zeros((n, 0))
        K = np.where(np.isfinite(K), K, np.nan)

        med = np.zeros(K.shape[1], dtype=np.float64)
        for j in range(K.shape[1]):
            finite_j = K[np.isfinite(K[:, j]), j]
            med[j] = float(np.median(finite_j)) if finite_j.size else 0.0
        self.medians_ = med

        # Decide which columns get missingness indicators.
        if self.miss_ind_thresh is not None and K.shape[1]:
            miss_frac = np.mean(np.isnan(K), axis=0)
            self.miss_cols_idx_ = np.flatnonzero(miss_frac >= self.miss_ind_thresh)
        else:
            self.miss_cols_idx_ = np.array([], dtype=int)

        M = self._apply_impute(K)
        self.clip_ok_ = np.array(
            [len(np.unique(M[:, j])) > 15 for j in range(M.shape[1])], dtype=bool
        )
        self.qlo_vals_ = np.zeros(K.shape[1])
        self.qhi_vals_ = np.zeros(K.shape[1])
        if self.winsor and M.shape[1]:
            for j in range(M.shape[1]):
                if self.clip_ok_[j]:
                    self.qlo_vals_[j] = np.quantile(M[:, j], self.q_lo)
                    self.qhi_vals_[j] = np.quantile(M[:, j], self.q_hi)
                else:
                    self.qlo_vals_[j] = -np.inf
                    self.qhi_vals_[j] = np.inf
        W = self._apply_clip(M)
        self.mean_ = W.mean(axis=0) if W.shape[1] else np.array([])
        sd = W.std(axis=0) if W.shape[1] else np.array([])
        self.scale_ = np.where(sd < 1e-6, 1.0, sd)
        return self

    def _apply_impute(self, K: np.ndarray) -> np.ndarray:
        M = K.copy()
        if self.impute_median and M.shape[1]:
            bad = ~np.isfinite(M)
            if bad.any():
                M[bad] = np.take(self.medians_, np.where(bad)[1])
        return np.where(np.isfinite(M), M, 0.0) if self.impute_median else M

    def _apply_clip(self, M: np.ndarray) -> np.ndarray:
        if not self.winsor or M.shape[1] == 0:
            return M
        return np.clip(M, self.qlo_vals_, self.qhi_vals_)

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            # Reindex by column name when names were used; missing names become NaN column.
            missing_cols = [c for c in self.keep_cols_ if c not in X.columns]
            if missing_cols:
                X = X.copy()
                for c in missing_cols:
                    X[c] = np.nan
            A = X.loc[:, list(self.keep_cols_)].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            A = arr[:, self._keep_idx].copy()
        A = np.where(np.isfinite(A), A, np.nan)
        inds = A[:, self.miss_cols_idx_].copy() if self.miss_cols_idx_.size else None
        if inds is not None:
            inds = np.isnan(inds).astype(np.float64)

        M = self._apply_impute(A)
        W = self._apply_clip(M)
        if self.standardize:
            W = (W - self.mean_) / self.scale_
        W = np.where(np.isfinite(W), W, 0.0) if self.impute_median else np.where(np.isfinite(W), W, np.nan)
        if inds is not None:
            W = np.hstack([W, inds])
        return W


# ----------------------------------------------------------------------
# 1. L2 Cox Proportional Hazards (Breslow ties), own NumPy/SciPy optimizer
# ----------------------------------------------------------------------
class CoxBreslowModel:
    def __init__(self, l2: float = 0.5, maxiter: int = 200, prep: TabularPrep | None = None):
        self.l2 = float(l2)
        self.maxiter = int(maxiter)
        self.prep = prep if prep is not None else TabularPrep(
            impute_median=True, standardize=True, winsor=True, miss_ind_thresh=0.15
        )
        self.w_: np.ndarray | None = None

    def fit(self, X, time, event) -> "CoxBreslowModel":
        t = np.asarray(time, dtype=np.float64).ravel()
        e = np.asarray(event, dtype=np.float64).ravel()
        Xraw = self.prep.fit(X).transform(X)
        self.mu_ = Xraw.mean(axis=0)
        Xp = Xraw - self.mu_

        order = np.argsort(-t, kind="mergesort")  # descending times -> prefix is risk set R_k
        ts, es, Xs = t[order], e[order], Xp[order]
        n, p = Xs.shape
        if n < 2 or es.sum() < 1 or p == 0:
            self.w_ = np.zeros(p, dtype=np.float64)
            return self

        uniq_end = np.r_[np.nonzero(ts[:-1] != ts[1:])[0], len(ts) - 1]
        dN = np.add.reduceat(es, np.r_[0, uniq_end[:-1] + 1])
        n_events = max(float(es.sum()), 1.0)
        l2 = self.l2

        def fun(w: np.ndarray):
            eta = Xs @ w
            # Stable log-sum-exp via shift so exp never overflows even for large trial steps.
            shift = float(np.max(eta))
            ex = np.exp(np.clip(eta - shift, -80.0, 80.0))
            s0_grp = np.cumsum(ex)[uniq_end]
            log_s0 = np.log(np.maximum(s0_grp, 1e-300)) + shift
            s1_grp = np.cumsum(ex[:, None] * Xs, axis=0)[uniq_end]
            nll = -np.dot(es, eta) + np.dot(dN, log_s0)
            grad_nll = -np.dot(es, Xs) + (dN / np.maximum(s0_grp, 1e-300)) @ s1_grp
            loss = (nll / n_events) + 0.5 * l2 * float(np.dot(w, w))
            g = grad_nll / n_events + l2 * w
            return float(loss), g

        res = minimize(fun, np.zeros(p, dtype=np.float64), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter, "ftol": 1e-10, "gtol": 1e-6})
        self.w_ = res.x
        return self

    def predict(self, X) -> np.ndarray:
        Xp = self.prep.transform(X)
        return (Xp - self.mu_) @ self.w_


# ----------------------------------------------------------------------
# Kaplan-Meier and Nelson-Aalen helpers (numpy only)
# ----------------------------------------------------------------------
def nelson_aalen(t: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique event times, cumulative baseline hazard at those times)."""
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=bool)
    ev_times = np.unique(t[e])
    if ev_times.size == 0:
        return ev_times, np.zeros_like(ev_times)
    d = np.array([( (t == tt) & e ).sum() for tt in ev_times], dtype=float)
    risk = np.array([ (t >= tt).sum() for tt in ev_times], dtype=float)
    h = np.cumsum(d / np.maximum(risk, 1.0))
    return ev_times, h


def km_censor_surv(t: np.ndarray, e: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
    """Kaplan-Meier estimator of CENSORING survival G(t) evaluated at eval_times.

    Censoring events occur where e == 0. At ties between death/progression and censoring,
    events (e==1) are treated as occurring just before censorings (standard convention).
    """
    t = np.asarray(t, dtype=float)
    cens = ~np.asarray(e, dtype=bool)
    times = np.unique(t)
    times.sort()
    surv = 1.0
    out_t: list[float] = []
    out_s: list[float] = []
    for tt in times:
        risk = int((t >= tt).sum())
        dc = int(((t == tt) & cens).sum())
        if risk > 0 and dc > 0:
            surv *= max(0.0, 1.0 - dc / risk)
        out_t.append(float(tt))
        out_s.append(surv)
    out_t_a = np.array(out_t)
    out_s_a = np.array(out_s)
    pos = np.searchsorted(out_t_a, np.asarray(eval_times, dtype=float), side="right") - 1
    res = np.where(pos >= 0, out_s_a[np.maximum(pos, 0)], 1.0)
    return np.clip(res, 1e-6, 1.0)


# ----------------------------------------------------------------------
# 2. ExtraTrees on Martingale residuals (ETMart)
# ----------------------------------------------------------------------
class MartingaleETModel:
    def __init__(self, n_estimators: int = 400, min_samples_leaf: int = 20,
                 max_features: float = 0.3, max_depth: int | None = None, seed: int = 42):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, X, time, event) -> "MartingaleETModel":
        from sklearn.ensemble import ExtraTreesRegressor

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True)
        Xp = self.prep.fit(X).transform(X)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        ev_t, cumh = nelson_aalen(t, e)
        pos = np.searchsorted(ev_t, t, side="right") - 1
        H0 = np.where(pos >= 0, cumh[np.maximum(pos, 0)], 0.0)
        mart = e.astype(float) - H0  # high positive = event occurred early (high risk)
        self.model_ = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_depth=self.max_depth,
            random_state=self.seed,
            n_jobs=N_THREADS,
        )
        self.model_.fit(Xp, mart)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(self.prep.transform(X))


# ----------------------------------------------------------------------
# 3. XGBoost Cox (survival:cox)
# ----------------------------------------------------------------------
class XGBCoxModel:
    def __init__(self, params: dict | None = None, rounds: int = 350, seed: int = 42):
        self.rounds = rounds
        self.seed = seed
        base = dict(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            eta=0.025,
            max_depth=2,
            subsample=0.85,
            colsample_bytree=0.65,
            colsample_bynode=0.65,
            min_child_weight=5.0,
            reg_lambda=5.0,
            reg_alpha=0.05,
            nthread=N_THREADS,
            tree_method="hist",
            random_state=seed,
        )
        if params:
            base.update(params)
        base["random_state"] = seed
        self.params = base

    def fit(self, X, time, event) -> "XGBCoxModel":
        import xgboost as xgb

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True, min_nonnull=10, min_nonzero=3)
        Xp = self.prep.fit(X).transform(X)
        dur = np.clip(np.asarray(time, dtype=float), 1.0, None)
        e = np.asarray(event, dtype=int)
        # XGBoost survival:cox convention: label > 0 => event at label; label < 0 => right-censored at -label.
        y = np.where(e == 1, dur, -dur)
        dmat = xgb.DMatrix(Xp, label=y, missing=np.nan)
        self.model_ = xgb.train(self.params, dmat, num_boost_round=self.rounds, verbose_eval=False)
        return self

    def predict(self, X) -> np.ndarray:
        import xgboost as xgb

        Xp = self.prep.transform(X)
        return self.model_.predict(xgb.DMatrix(Xp, missing=np.nan))


# ----------------------------------------------------------------------
# 4. XGBoost Accelerated Failure Time (survival:aft)
# ----------------------------------------------------------------------
class XGBAFTModel:
    def __init__(self, params: dict | None = None, rounds: int = 320, seed: int = 42):
        self.rounds = rounds
        self.seed = seed
        base = dict(
            objective="survival:aft",
            eval_metric="aft-nloglik",
            aft_loss_distribution="logistic",
            aft_loss_distribution_scale=1.5,
            eta=0.04,
            max_depth=3,
            subsample=0.85,
            colsample_bytree=0.75,
            # In XGBoost survival:aft Hessians per observation are small; min_child_weight>=5
            # can block ALL splits -> constant predictions! Keep min_child_weight small (0.5..2).
            min_child_weight=1.0,
            reg_lambda=5.0,
            nthread=N_THREADS,
            tree_method="hist",
            random_state=seed,
        )
        if params:
            base.update(params)
        base["random_state"] = seed
        self.params = base

    def fit(self, X, time, event) -> "XGBAFTModel":
        import xgboost as xgb

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True, min_nonnull=10, min_nonzero=3)
        Xp = self.prep.fit(X).transform(X)
        dur = np.clip(np.asarray(time, dtype=float), 1.0, None)
        e = np.asarray(event, dtype=int)
        lower = dur
        upper = np.where(e == 1, dur, np.inf)
        # base_score in XGBoost AFT is expressed in original time units (internally log-transformed);
        # anchor at median observed duration on training fold so initial log survival is calibrated.
        params = dict(self.params)
        if "base_score" not in params:
            params["base_score"] = float(np.median(dur))
        dmat = xgb.DMatrix(Xp, missing=np.nan)
        dmat.set_float_info("label_lower_bound", lower)
        dmat.set_float_info("label_upper_bound", upper)
        self.model_ = xgb.train(params, dmat, num_boost_round=self.rounds, verbose_eval=False)
        return self

    def predict(self, X) -> np.ndarray:
        import xgboost as xgb

        Xp = self.prep.transform(X)
        # output_margin=True returns log predicted survival time; negate so higher = higher risk.
        marg = self.model_.predict(xgb.DMatrix(Xp, missing=np.nan), output_margin=True)
        return -np.asarray(marg, dtype=float)


# ----------------------------------------------------------------------
# 5. CatBoost Cox (loss_function="Cox")
# ----------------------------------------------------------------------
class CatCoxModel:
    def __init__(self, params: dict | None = None, iterations: int = 380, depth: int = 4,
                 lr: float = 0.035, l2: float = 10.0, seed: int = 42):
        self.iterations = iterations
        self.depth = depth
        self.lr = lr
        self.l2 = l2
        self.seed = seed
        self.extra = dict(params or {})

    def fit(self, X, time, event) -> "CatCoxModel":
        from catboost import CatBoostRegressor

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True, min_nonnull=10, min_nonzero=3)
        Xp = self.prep.fit(X).transform(X)
        dur = np.clip(np.asarray(time, dtype=float), 1.0, None)
        e = np.asarray(event, dtype=int)
        # CatBoost Cox label: positive = event time, negative = censored time (-t).
        y = np.where(e == 1, dur, -dur)
        kw = dict(
            loss_function="Cox",
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.lr,
            l2_leaf_reg=self.l2,
            random_seed=self.seed,
            thread_count=N_THREADS,
            verbose=False,
            allow_writing_files=False,
        )
        kw.update(self.extra)
        self.model_ = CatBoostRegressor(**kw)
        self.model_.fit(Xp, y)
        return self

    def predict(self, X) -> np.ndarray:
        # Verified numerically: CatBoost 'Cox' raw output increases with risk.
        return self.model_.predict(self.prep.transform(X))


# ----------------------------------------------------------------------
# 5b. CatBoost Accelerated Failure Time (SurvivalAft) — heavy-tailed options
# ---------------------------------------------------------------------
# Official CatBoost SurvivalAft target layout (verified against CatBoost docs & tests):
#   2D array (n, 2): col0 = t_i0 (left interval bound = observed time t),
#                    col1 = t_i1: equals t_i0 for exact event; equals -1 for right-censoring
#                    (interval [t_i0, +inf)).
#   Prediction a = model.predict(X) is log survival time -> HIGHER a = LONGER survival
#   -> progression risk = -a. Loss dist options: 'Normal', 'Logistic', 'Extreme'
#   (in Logistic 'scale' parameter can be appended e.g. ':dist=Logistic;scale=0.8').
class CatAFTModel:
    def __init__(self, dist: str = "Normal", iterations: int = 420, depth: int = 4,
                 lr: float = 0.04, l2: float = 8.0, scale: float | None = None,
                 seed: int = 42):
        self.dist = dist
        self.iterations = iterations
        self.depth = depth
        self.lr = lr
        self.l2 = l2
        self.scale = scale
        self.seed = seed

    def _loss(self) -> str:
        s = f"SurvivalAft:dist={self.dist}"
        if self.scale is not None:
            s += f";scale={self.scale}"
        return s

    def fit(self, X, time, event) -> "CatAFTModel":
        from catboost import CatBoostRegressor

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True, min_nonnull=10, min_nonzero=3)
        Xp = self.prep.fit(X).transform(X)
        dur = np.clip(np.asarray(time, dtype=float), 1.0, None)
        e = np.asarray(event, dtype=int)
        y = np.column_stack([dur, np.where(e == 1, dur, -1.0)])
        self.model_ = CatBoostRegressor(
            loss_function=self._loss(),
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.lr,
            l2_leaf_reg=self.l2,
            random_seed=self.seed,
            thread_count=N_THREADS,
            verbose=False,
            allow_writing_files=False,
        )
        self.model_.fit(Xp, y)
        return self

    def predict(self, X) -> np.ndarray:
        return -np.asarray(self.model_.predict(self.prep.transform(X)), dtype=float)


# ----------------------------------------------------------------------
# 6. Horizon-specific binary classifiers with IPCW (inverse probability of censoring weights)
# ----------------------------------------------------------------------
class HorizonCatModel:
    def __init__(self, horizons: tuple[int, ...] = (180, 365, 650),
                 iterations: int = 260, depth: int = 4, lr: float = 0.035, l2: float = 12.0,
                 seed: int = 42, horizon_weights: tuple[float, ...] | None = None):
        self.horizons = tuple(horizons)
        self.iterations = iterations
        self.depth = depth
        self.lr = lr
        self.l2 = l2
        self.seed = seed
        self.horizon_weights = horizon_weights

    def fit(self, X, time, event) -> "HorizonCatModel":
        from catboost import CatBoostClassifier

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True, min_nonnull=10, min_nonzero=3)
        Xp = self.prep.fit(X).transform(X)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        self.models_ = []
        self.w_hor_ = self.horizon_weights or tuple(1.0 for _ in self.horizons)

        for h in self.horizons:
            known = (e == 1) | (t >= h)
            y = ((e == 1) & (t < h)).astype(int)
            # IPCW weights using KM estimate of censoring survival evaluated at min(t, h).
            g_surv = km_censor_surv(t, e, np.minimum(t, h))
            w = 1.0 / np.maximum(g_surv, 0.15)
            model = CatBoostClassifier(
                iterations=self.iterations,
                depth=self.depth,
                learning_rate=self.lr,
                l2_leaf_reg=self.l2,
                random_seed=self.seed + int(h),
                thread_count=N_THREADS,
                verbose=False,
                allow_writing_files=False,
                auto_class_weights=None,
            )
            if known.sum() >= 20 and len(np.unique(y[known])) == 2:
                model.fit(Xp[known], y[known], sample_weight=w[known])
                self.models_.append(model)
            else:
                self.models_.append(None)
        return self

    def predict(self, X) -> np.ndarray:
        Xp = self.prep.transform(X)
        acc = np.zeros(Xp.shape[0], dtype=float)
        wsum = 0.0
        for m, w in zip(self.models_, self.w_hor_):
            if m is not None:
                p = m.predict_proba(Xp)[:, 1]
            else:
                p = np.zeros(Xp.shape[0])
            acc += w * p
            wsum += w
        return acc / max(wsum, 1e-12)  # higher probability of progression = higher risk


class HorizonETModel:
    """ExtraTrees horizon models (diverse non-boosting inductive bias)."""

    def __init__(self, horizons: tuple[int, ...] = (180, 400, 750), n_estimators: int = 350,
                 min_samples_leaf: int = 20, max_features: float = 0.25, seed: int = 42):
        self.horizons = tuple(horizons)
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, time, event) -> "HorizonETModel":
        from sklearn.ensemble import ExtraTreesClassifier

        self.prep = TabularPrep(impute_median=True, standardize=False, winsor=True)
        Xp = self.prep.fit(X).transform(X)
        t = np.asarray(time, dtype=float)
        e = np.asarray(event, dtype=int)
        self.models_ = []
        for h in self.horizons:
            known = (e == 1) | (t >= h)
            y = ((e == 1) & (t < h)).astype(int)
            g_surv = km_censor_surv(t, e, np.minimum(t, h))
            w = 1.0 / np.maximum(g_surv, 0.15)
            model = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.seed + int(h),
                n_jobs=N_THREADS,
                class_weight=None,
            )
            if known.sum() >= 20 and len(np.unique(y[known])) == 2:
                model.fit(Xp[known], y[known], sample_weight=w[known])
                self.models_.append(model)
            else:
                self.models_.append(None)
        return self

    def predict(self, X) -> np.ndarray:
        Xp = self.prep.transform(X)
        acc = np.zeros(Xp.shape[0], dtype=float)
        cnt = 0
        for m in self.models_:
            if m is not None:
                acc += m.predict_proba(Xp)[:, 1]
                cnt += 1
        return acc / max(cnt, 1)
