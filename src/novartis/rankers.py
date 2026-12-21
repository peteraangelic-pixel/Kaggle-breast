"""Survival ranking models & three proven recipe ensembles (pure CPU libraries).

Higher `predict(X)` always means HIGHER progression risk (earlier progression).
Time convention: models receive `T = PROGRESSDAY` (days from day 0; all patients are
landmark survivors at day 99). Cox likelihood and pair rankings are shift-invariant.
Only `XGBAFT` (not used in main blend) would need PROGRESSDAY-99; CatBoost AFT uses
`PROGRESSDAY` directly as in caoyupeng's and prvsiyan's LB-0.71 notebooks.

Libraries required at runtime: numpy, scipy, pandas, scikit-learn, xgboost, catboost.
NO lifelines, NO scikit-survival, NO torch needed on CPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import SplineTransformer

from . import native


def _nt() -> int:
    import os
    try:
        return int(os.environ.get("NBC_THREADS", str(min(4, os.cpu_count() or 2))))
    except Exception:
        return 2


def rk01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n == 0:
        return arr.copy()
    return rankdata(np.nan_to_num(arr, nan=0.0), method="average") / (n + 1.0)


def prank(x: np.ndarray) -> np.ndarray:
    return norm.ppf(np.clip(rk01(x), 1e-4, 1.0 - 1e-4))


# =============================================================================
# Preprocessing (fit strictly on training rows)
# =============================================================================
class ScalePrep:
    """Median fill, optional [q01, q99] winsorisation, optional missing flags, optional RankGauss."""

    def __init__(self, rank_gauss: bool = False, flags: bool = False,
                 clip_q: bool = True, zclip: float | None = None):
        self.rank_gauss = rank_gauss
        self.flags = flags
        self.clip_q = clip_q
        self.zclip = zclip
        self._np_pack = None

    def fit(self, X: pd.DataFrame) -> "ScalePrep":
        X = X.astype(float)
        self.cols = list(X.columns)
        self._np_pack = None
        if native.available():
            try:
                x_mat = np.ascontiguousarray(X.to_numpy(dtype=np.float64))
                pack = native.prep_fit(x_mat, self.rank_gauss, self.flags, self.clip_q)
                if pack is not None:
                    self._np_pack = pack
                    self.med = pd.Series(pack["med"], index=self.cols, dtype=float)
                    self.lo = pd.Series(pack["lo"], index=self.cols, dtype=float)
                    self.hi = pd.Series(pack["hi"], index=self.cols, dtype=float)
                    self.fl = [self.cols[int(j)] for j in pack["fl"]]
                    self.rg = {}
                    rv = pack["rg_vals"]
                    n_tr = int(pack["n_tr"])
                    for r in range(int(pack["n_rg"])):
                        j = int(pack["rg_cols"][r])
                        self.rg[j] = np.array(rv[r * n_tr:(r + 1) * n_tr], dtype=np.float64, copy=True)
                    self.mu = np.array(pack["mu"], dtype=np.float64, copy=True)
                    self.sd = np.array(pack["sd"], dtype=np.float64, copy=True)
                    return self
            except Exception:
                self._np_pack = None
        self.med = X.median().fillna(0.0)
        self.lo = X.quantile(0.01).fillna(0.0)
        self.hi = X.quantile(0.99).fillna(0.0)
        self.fl = [c for c in self.cols if X[c].isna().mean() > 0.05] if self.flags else []
        A = self._base_arr(X)
        self.rg: dict[int, np.ndarray] = {}
        if self.rank_gauss:
            for j in range(A.shape[1]):
                colv = A[:, j]
                if len(np.unique(colv)) > 10:
                    self.rg[j] = np.sort(colv)
            A = self._apply_rg(A)
        self.mu = A.mean(axis=0)
        sd = A.std(axis=0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        return self

    def _base_arr(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[self.cols].astype(float).fillna(self.med)
        if self.clip_q:
            Z = Z.clip(self.lo, self.hi, axis=1)
        arr = Z.to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        if self.fl:
            fl_arr = X[self.fl].isna().to_numpy(dtype=np.float64)
            arr = np.hstack([arr, fl_arr])
        return np.ascontiguousarray(arr, dtype=np.float64)

    def _apply_rg(self, A: np.ndarray) -> np.ndarray:
        A = A.copy()
        for j, vals in self.rg.items():
            x = A[:, j]
            r = 0.5 * (np.searchsorted(vals, x, side="left") + np.searchsorted(vals, x, side="right"))
            u = np.clip((r + 0.5) / (len(vals) + 1.0), 1e-4, 1.0 - 1e-4)
            A[:, j] = norm.ppf(u)
        return A

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self._np_pack is not None and native.available():
            try:
                x_mat = np.ascontiguousarray(X[self.cols].astype(float).to_numpy(dtype=np.float64))
                out = native.prep_transform(self._np_pack, x_mat, self.zclip)
                if out is not None:
                    return out
            except Exception:
                pass
        A = self._apply_rg(self._base_arr(X)) if self.rg else self._base_arr(X)
        Z = (A - self.mu) / self.sd
        if self.zclip is not None:
            Z = np.clip(Z, -self.zclip, self.zclip)
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# Loss helpers (vectorised O(n) Cox gradient via prefix risk sets & reverse cumsum)
# =============================================================================
def _pairs(t: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if native.available():
        res = native.build_pairs(t, e)
        if res is not None:
            return res
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    i, j = np.where(ok & (e[:, None] == 1))
    return i, j


def _cox_nll_grad(beta: np.ndarray, Z: np.ndarray, e_ord: np.ndarray, end: np.ndarray,
                  n: int, l2: float, l1: float = 0.0, eps: float = 1e-4):
    eta = np.clip(Z @ beta, -30.0, 30.0)
    w = np.exp(eta)
    at_risk = np.maximum(np.cumsum(w)[end], 1e-300)
    pull = np.cumsum(np.bincount(end, e_ord / at_risk, n)[::-1])[::-1]
    loss = float((e_ord @ (np.log(at_risk) - eta)) / n + 0.5 * l2 * float(beta @ beta))
    grad = Z.T @ (w * pull - e_ord) / n + l2 * beta
    if l1 > 0.0:
        sb = np.sqrt(beta * beta + eps)
        loss += l1 * float(sb.sum())
        grad = grad + l1 * beta / sb
    return loss, grad


# =============================================================================
# Models
# =============================================================================
class CoxBreslowRG:
    """Ridge (or elastic-net via smooth L1) Cox with Breslow ties on L-BFGS."""

    def __init__(self, l2: float = 1.5, l1: float = 0.0, rank_gauss: bool = True,
                 flags: bool = False, clip_q: bool = True, zclip: float | None = None,
                 maxiter: int = 400):
        self.l2, self.l1 = l2, l1
        self.prep_kw = dict(rank_gauss=rank_gauss, flags=flags, clip_q=clip_q, zclip=zclip)
        self.maxiter = maxiter

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(**self.prep_kw).fit(X)
        Z = self.prep.transform(X)
        t = np.asarray(T, dtype=float)
        e = np.asarray(E, dtype=float)
        o = np.argsort(-t, kind="stable")
        Zo, eo, to = Z[o], e[o], t[o]
        n = len(to)
        end = np.searchsorted(-to, -to, side="right") - 1
        obj = None
        if native.available():
            zo_c = np.ascontiguousarray(Zo, dtype=np.float64)
            obj = native.cox_loss_grad_fn(
                zo_c, np.ascontiguousarray(zo_c.T), np.ascontiguousarray(eo, dtype=np.float64),
                end.astype(np.uint32), float(self.l2), float(self.l1), 1e-4,
            )
        if obj is not None:
            res = minimize(obj, np.zeros(Zo.shape[1]), jac=True, method="L-BFGS-B",
                           options={"maxiter": self.maxiter})
        else:
            res = minimize(_cox_nll_grad, np.zeros(Zo.shape[1]),
                           args=(Zo, eo, end, n, self.l2, self.l1),
                           jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter})
        self.beta = res.x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.prep.transform(X) @ self.beta


class PolyPairRG:
    """Degree-2 polynomial RKHS pairwise logistic ranker (caoyupeng kernel member)."""

    def __init__(self, l2: float = 0.015, c_poly: float = 0.30, alpha: float = 0.0,
                 rank_gauss: bool = True, zclip: float | None = None, maxiter: int = 80):
        self.l2, self.c_poly, self.alpha = l2, c_poly, alpha
        self.rank_gauss, self.zclip, self.maxiter = rank_gauss, zclip, maxiter

    def _gram(self, A, B):
        p = A.shape[1]
        L = (A @ B.T) / max(p, 1)
        return L + self.c_poly * (L * L)

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(rank_gauss=self.rank_gauss, flags=False, clip_q=True, zclip=self.zclip).fit(X)
        Z = self.prep.transform(X)
        t = np.asarray(T, dtype=float)
        e = np.asarray(E, dtype=int)
        i, j = _pairs(t, e)
        n = len(t)
        self.Z_tr = Z
        self.K_tr = self._gram(Z, Z)
        if self.alpha > 0 and len(i):
            w = np.maximum(np.log(np.maximum(t[j], 1.0) / np.maximum(t[i], 1.0)), 1e-3) ** self.alpha
        else:
            w = np.ones(len(i), dtype=float)
        w = w / max(w.sum(), 1e-12)
        l2 = self.l2
        K = np.ascontiguousarray(self.K_tr)

        obj = None
        if native.available() and len(i) >= 10:
            obj = native.kernel_pair_fn(K, np.asarray(i, dtype=np.uint32), np.asarray(j, dtype=np.uint32),
                                        wts=w, do_clip=True, l2=l2)
        if obj is None and len(i) >= 10:
            i_idx, j_idx = i, j
            w_np = np.asarray(w, dtype=np.float64)

            def obj(a):
                s = np.clip(K @ a, -30.0, 30.0)
                d = s[j_idx] - s[i_idx]
                val = float(np.sum(w_np * np.logaddexp(0.0, d)) + 0.5 * l2 * float(a @ s))
                g = w_np * expit(d)
                ds = np.bincount(j_idx, g, minlength=n) - np.bincount(i_idx, g, minlength=n)
                return val, K @ ds + l2 * s

        if len(i) < 10:
            self.a = np.zeros(n, dtype=float)
        else:
            self.a = minimize(obj, np.zeros(n), jac=True, method="L-BFGS-B",
                              options={"maxiter": self.maxiter, "maxls": 20}).x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.prep.transform(X)
        K = self._gram(Z, self.Z_tr)
        return K @ self.a


class KernelPairM:
    """Mohsen `kpair`: linear + g*L^2 Gram on z-scored clipped features, RKHS penalty in dual."""

    def __init__(self, g: float = 0.3, l2: float = 0.015, maxiter: int = 200):
        self.g, self.l2, self.maxiter = g, l2, maxiter

    def _gram(self, A, B):
        L = (A @ B.T) / max(A.shape[1], 1)
        return L + self.g * L * L

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(rank_gauss=False, flags=False, clip_q=True, zclip=4.0).fit(X)
        Z = self.prep.transform(X)
        t, e = np.asarray(T, dtype=float), np.asarray(E, dtype=int)
        i, j = _pairs(t, e)
        n = len(t)
        self.Z_tr = Z
        K = self._gram(Z, Z)
        self.K_tr = K
        l2 = self.l2
        m = max(len(i), 1)
        obj = None
        if native.available():
            obj = native.kernel_pair_fn(np.ascontiguousarray(K), np.asarray(i, dtype=np.uint32),
                                        np.asarray(j, dtype=np.uint32), wts=None, do_clip=False, l2=l2)
        if obj is None:
            def obj(a):
                s = K @ a
                d = s[j] - s[i]
                g = expit(d) / m
                ds = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
                return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * float(a @ s)), K @ ds + l2 * s

        self.a = minimize(obj, np.zeros(n), jac=True, method="L-BFGS-B",
                          options={"maxiter": self.maxiter}).x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.prep.transform(X)
        return self._gram(Z, self.Z_tr) @ self.a


class LinearPairM:
    """Mohsen `pairrank`: linear pairwise logistic ranker (l2 penalty on w)."""

    def __init__(self, l2: float = 0.75):
        self.l2 = l2

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(rank_gauss=False, flags=False, clip_q=True, zclip=None).fit(X)
        Z = self.prep.transform(X)
        t, e = np.asarray(T, dtype=float), np.asarray(E, dtype=int)
        i, j = _pairs(t, e)
        n = len(t)
        m = max(len(i), 1)
        l2 = self.l2
        obj = None
        if native.available():
            zc = np.ascontiguousarray(Z, dtype=np.float64)
            obj = native.linear_pair_fn(zc, np.ascontiguousarray(zc.T), np.asarray(i, dtype=np.uint32),
                                        np.asarray(j, dtype=np.uint32), l2)
        if obj is None:
            def obj(w):
                s = np.clip(Z @ w, -30.0, 30.0)
                d = s[j] - s[i]
                g = expit(d) / m
                ng = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
                return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * (w @ w)), Z.T @ ng + l2 * w

        self.w = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 300}).x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.prep.transform(X) @ self.w


class SplinePairM:
    """caoyupeng `SplinePairwise`: linear + 16 clinical spline curves on RankGauss features."""

    CURVES = {
        "p_logdx", "m_recency_start_730", "m_recency_end_365", "m_last_start_over_dx",
        "v_PULSE_PRESSURE_mean", "v_SHOCK_INDEX_mean", "v_SYSBP_mean", "v_BMI_mean",
        "v_wpct_last", "g_QTINTERV_delta", "g_QTCF_R_mean", "g_EGHEARTRAT_delta",
        "q_GLOBAL_RESERVE_mean", "q_SCORE2_mean", "q_SCORE5_mean", "e_ECOG_mean",
    }

    def __init__(self, l2: float = 2.0):
        self.l2 = l2

    def _xform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            self.st = ScalePrep(rank_gauss=True, flags=False, clip_q=True, zclip=None).fit(X)
        Z = self.st.transform(X)
        if fit:
            self.at = [k for k, c in enumerate(self.st.cols) if c in self.CURVES]
        if self.at:
            if fit:
                self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
                S = self.sp.fit_transform(Z[:, self.at])
                self.s_mu = S.mean(axis=0)
                self.s_sd = np.where(S.std(axis=0) > 1e-6, S.std(axis=0), 1.0)
            else:
                S = self.sp.transform(Z[:, self.at])
            S = (S - self.s_mu) / self.s_sd
            return np.ascontiguousarray(np.hstack([Z, 0.5 * S]), dtype=np.float64)
        return np.ascontiguousarray(Z, dtype=np.float64)

    def fit(self, X: pd.DataFrame, T, E):
        Z = self._xform(X, fit=True)
        t, e = np.asarray(T, dtype=float), np.asarray(E, dtype=int)
        i, j = _pairs(t, e)
        n = len(t)
        m = max(len(i), 1)
        l2 = self.l2
        obj = None
        if native.available():
            zc = np.ascontiguousarray(Z, dtype=np.float64)
            obj = native.linear_pair_fn(zc, np.ascontiguousarray(zc.T), np.asarray(i, dtype=np.uint32),
                                        np.asarray(j, dtype=np.uint32), l2)
        if obj is None:
            def obj(w):
                s = np.clip(Z @ w, -30.0, 30.0)
                d = s[j] - s[i]
                g = expit(d) / m
                ng = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
                return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * float(w @ w)), Z.T @ ng + l2 * w

        self.w = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 400}).x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._xform(X, fit=False) @ self.w


class PairElasticNetM:
    """caoyupeng `PairwiseElasticNet` in pure numpy: 200 accelerated proximal steps."""

    def __init__(self, l1: float = 0.002, l2: float = 3.0, max_iter: int = 200):
        self.l1, self.l2, self.max_iter = l1, l2, max_iter

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(rank_gauss=True, flags=False, clip_q=True, zclip=None).fit(X)
        Z = self.prep.transform(X)
        t, e = np.asarray(T, dtype=float), np.asarray(E, dtype=int)
        i, j = _pairs(t, e)
        n, p = Z.shape
        m = max(len(i), 1)
        l1, l2 = self.l1, self.l2
        w = np.zeros(p)
        y = np.zeros(p)
        tk = 1.0
        step = 1.0 / (l2 + 0.5 * float((Z * Z).sum(axis=1).mean()) + 1e-6)
        if native.available():
            zc = np.ascontiguousarray(Z, dtype=np.float64)
            w_fast = native.pairenet_fit(zc, np.ascontiguousarray(zc.T),
                                         np.asarray(i, dtype=np.uint32), np.asarray(j, dtype=np.uint32),
                                         l1, l2, self.max_iter, step)
            if w_fast is not None:
                self.w = w_fast
                return self
        thr = step * l1
        for _ in range(self.max_iter):
            s = np.clip(Z @ y, -30.0, 30.0)
            g = expit(s[j] - s[i]) / m
            ng = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
            z_next = y - step * (Z.T @ ng + l2 * y)
            w_next = np.sign(z_next) * np.maximum(np.abs(z_next) - thr, 0.0)
            tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
            y = w_next + ((tk - 1.0) / tk_next) * (w_next - w)
            w, tk = w_next, tk_next
        self.w = w
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.prep.transform(X) @ self.w


class MultiScaleCatAFTM:
    """CatBoost SurvivalAft (Normal distribution, multiple noise scales & seeds).

    Label convention (CatBoost): column 0 = lower time bound T, column 1 = upper bound
    (T for progression events, -1 for right-censored patients).
    Returns risk = -predicted log survival time.
    """

    def __init__(self, seeds=(11, 29, 47, 73), quick: bool = False):
        self.seeds = tuple(seeds)
        self.quick = quick

    def fit(self, X, T, E):
        from catboost import CatBoostRegressor

        Xv = _clean_float_mat(X)
        t = np.asarray(T, dtype=float)
        e = np.asarray(E, dtype=int)
        y = np.column_stack([t, np.where(e == 1, t, -1.0)])
        menu = [(0.60, 30.0, 600), (0.75, 35.0, 580), (0.55, 35.0, 620), (0.85, 30.0, 550)]
        self.models = []
        nt = _nt()
        for k, seed in enumerate(self.seeds):
            sc, l2, it = menu[k % len(menu)]
            if self.quick:
                it = max(180, int(it * 0.55))
            m = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={sc}",
                iterations=it, depth=2, learning_rate=0.02, l2_leaf_reg=l2,
                rsm=0.35, subsample=0.75, random_seed=int(seed), thread_count=nt,
                verbose=False, allow_writing_files=False,
            )
            m.fit(Xv, y)
            self.models.append(m)
        return self

    def predict(self, X) -> np.ndarray:
        Xv = _clean_float_mat(X)
        return np.mean([-m.predict(Xv) for m in self.models], axis=0)


def _clean_float_mat(X) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32) if isinstance(X, np.ndarray) else np.asarray(X.values, dtype=np.float32)
    arr = arr.copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def martingale_residual(T, E) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=float)
    _, at, size = np.unique(T, return_inverse=True, return_counts=True)
    still = len(E) - np.cumsum(size) + size
    return E - np.cumsum(np.bincount(at, E) / np.maximum(still, 1))[at]


class MartingaleETM:
    def __init__(self, n_estimators: int = 450, leaf: int = 15, mf: float = 0.25,
                 seed: int = 0, flags: bool = True, clip_q: bool = False):
        self.kw = dict(n_estimators=n_estimators, min_samples_leaf=leaf, max_features=mf,
                       random_state=seed, n_jobs=min(4, max(1, _nt())))
        self.flags, self.clip_q = flags, clip_q

    def fit(self, X: pd.DataFrame, T, E):
        self.prep = ScalePrep(rank_gauss=False, flags=self.flags, clip_q=self.clip_q, zclip=None).fit(X)
        Z = self.prep.transform(X)
        self.m = ExtraTreesRegressor(**self.kw).fit(Z, martingale_residual(T, E))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.prep.transform(X)
        return self.m.predict(Z)


class XGBCoxRisk:
    """XGBoost `survival:cox` (`label` negative = right-censored, `T` = follow-up day)."""

    def __init__(self, rounds: int = 400, depth: int = 2, seed: int = 0,
                 mcw: float = 5.0, reg_lambda: float = 5.0, eta: float = 0.02,
                 colsample_bytree: float | None = None, colsample_bynode: float | None = 0.5,
                 subsample: float = 0.8):
        self.rounds, self.depth, self.seed = rounds, depth, seed
        self.mcw, self.reg_lambda, self.eta = mcw, reg_lambda, eta
        self.cbt, self.cbn = colsample_bytree, colsample_bynode
        self.subsample = subsample

    def fit(self, X, T, E):
        import xgboost as xgb

        Xv = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=np.float32).copy()
        Xv[~np.isfinite(Xv)] = np.nan
        self.ncols = Xv.shape[1]
        T = np.asarray(T, dtype=float)
        E = np.asarray(E, dtype=int)
        label = np.where(E == 1, T, -T)
        params = dict(
            objective="survival:cox", eta=self.eta, max_depth=self.depth,
            subsample=self.subsample, min_child_weight=self.mcw,
            reg_lambda=self.reg_lambda, nthread=_nt(), tree_method="hist",
            random_state=int(self.seed), seed=int(self.seed), verbosity=0,
        )
        if self.cbt is not None:
            params["colsample_bytree"] = self.cbt
        if self.cbn is not None:
            params["colsample_bynode"] = self.cbn
        dm = xgb.DMatrix(Xv, label=label, missing=np.nan)
        self.model = xgb.train(params, dm, num_boost_round=int(self.rounds), verbose_eval=False)
        return self

    def predict(self, X) -> np.ndarray:
        import xgboost as xgb

        Xv = np.asarray(X.values if isinstance(X, pd.DataFrame) else X, dtype=np.float32).copy()
        Xv[~np.isfinite(Xv)] = np.nan
        return self.model.predict(xgb.DMatrix(Xv, missing=np.nan), output_margin=True)


# =============================================================================
# Recipe ensembles (each: fit(view_df, T, E), predict(view_df) -> 1D risk)
# =============================================================================
class BioProbitRecipe:
    """caoyupeng-style 6-family probit blend on the compact pure-biological features."""

    def __init__(self, quick: bool = False):
        self.quick = quick

    def fit(self, X: pd.DataFrame, T, E):
        from .recipes import select_usable_c3

        self.cols = select_usable_c3(X)
        if not self.cols:
            self.cols = [c for c in X.columns if X[c].notna().any()][:50]
        Xs = X[self.cols]
        cat_seeds = (11, 29) if self.quick else (11, 29, 47, 73)
        self.members = [
            (0.26, PolyPairRG(l2=0.015, c_poly=0.30, alpha=0.0).fit(Xs, T, E)),
            (0.16, PolyPairRG(l2=0.015, c_poly=0.30, alpha=0.35).fit(Xs, T, E)),
            (0.10, SplinePairM(l2=2.0).fit(Xs, T, E)),
            (0.08, PairElasticNetM(l1=0.002, l2=3.0).fit(Xs, T, E)),
            (0.10, CoxBreslowRG(l2=1.5, rank_gauss=True, clip_q=True, zclip=None).fit(Xs, T, E)),
            (0.30, MultiScaleCatAFTM(seeds=cat_seeds, quick=self.quick).fit(Xs, T, E)),
        ]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = X[self.cols]
        total = np.zeros(len(Xs), dtype=float)
        wsum = sum(w for w, _ in self.members)
        for w, m in self.members:
            total = total + w * prank(m.predict(Xs))
        return total / max(wsum, 1e-12)


class MohsenV5Recipe:
    """Mohsen v5 equal-weight 6-member blend on count-free curated + domain features."""

    def __init__(self, quick: bool = False):
        self.quick = quick

    def fit(self, X: pd.DataFrame, T, E):
        from .recipes import select_mohsen_cols

        self.cols = {
            "dom": select_mohsen_cols(X, "dom_nocount"),
            "cur": select_mohsen_cols(X, "curated_nocount"),
            "nsc": select_mohsen_cols(X, "noschedcore_dom"),
        }
        for k, c in self.cols.items():
            if not c:
                self.cols[k] = list(X.columns[:50])
        Xdom = X[self.cols["dom"]]
        Xnsc = X[self.cols["nsc"]]
        Xcur = X[self.cols["cur"]]
        # scale coxen alpha from mohsen: l2 = alpha*(1-l1_ratio), l1 = alpha*l1_ratio, on median-filled z-scored features clipped [-5,5]
        self.m_dom_coxen = CoxBreslowRG(l2=0.03 * 0.1, l1=0.03 * 0.9, rank_gauss=False, clip_q=False, zclip=5.0).fit(Xdom, T, E)
        self.m_nsc_coxen = CoxBreslowRG(l2=0.04 * 0.1, l1=0.04 * 0.9, rank_gauss=False, clip_q=False, zclip=5.0).fit(Xnsc, T, E)

        n_xgb_seeds = 2 if self.quick else 5
        x_rounds = 200 if self.quick else 400
        self.xgb_models = [
            XGBCoxRisk(rounds=x_rounds, depth=1, seed=s, mcw=5.0, reg_lambda=5.0, eta=0.02,
                       colsample_bytree=0.5, colsample_bynode=None, subsample=0.8).fit(Xcur, T, E)
            for s in range(n_xgb_seeds)
        ]
        self.m_pair = LinearPairM(l2=0.75).fit(Xdom, T, E)

        n_et_seeds = 2 if self.quick else 3
        et_n = 220 if self.quick else 500
        self.et_models = [
            MartingaleETM(n_estimators=et_n, leaf=15, mf=0.3, seed=sd, flags=True, clip_q=False).fit(Xdom, T, E)
            for sd in (0, 1, 2)[:n_et_seeds]
        ]
        self.m_kpair = KernelPairM(g=0.3, l2=0.015).fit(Xdom, T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xdom = X[self.cols["dom"]]
        Xnsc = X[self.cols["nsc"]]
        Xcur = X[self.cols["cur"]]
        entries = [
            rk01(self.m_dom_coxen.predict(Xdom)),
            rk01(self.m_nsc_coxen.predict(Xnsc)),
            np.mean([rk01(m.predict(Xcur)) for m in self.xgb_models], axis=0),
            rk01(self.m_pair.predict(Xdom)),
            np.mean([rk01(m.predict(Xdom)) for m in self.et_models], axis=0),
            rk01(self.m_kpair.predict(Xdom)),
        ]
        return np.mean(entries, axis=0)


class ForkClinicalRecipe:
    """kalidenaiarys/prvsiyan `ForkClinical` on CORE1 and NOSCHED1 from `fe_v1_plain`."""

    SPARSE_PREF = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")

    def __init__(self, quick: bool = False):
        self.quick = quick

    def fit(self, X: pd.DataFrame, T, E):
        from .recipes import usable_v1_columns

        keep1 = usable_v1_columns(X)
        if not keep1:
            keep1 = list(X.columns[:100])
        self.core = [c for c in keep1 if not c.startswith("n_") and not c.startswith(self.SPARSE_PREF)]
        self.nos = [c for c in keep1 if not c.startswith("n_")]
        self.clin = [c for c in self.core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
        if not self.core:
            self.core = keep1
        if not self.nos:
            self.nos = keep1
        if not self.clin:
            self.clin = self.core[:40]

        Xcore, Xnos, Xclin = X[self.core], X[self.nos], X[self.clin]
        self.ridge = CoxBreslowRG(l2=1.0, rank_gauss=False, flags=True, clip_q=True, zclip=None).fit(Xcore, T, E)

        self.xgb0 = XGBCoxRisk(rounds=260 if self.quick else 400, depth=2, seed=11).fit(Xnos, T, E)
        self.et0 = MartingaleETM(n_estimators=240 if self.quick else 500, leaf=20, mf=0.3, seed=12, flags=True, clip_q=False).fit(Xcore, T, E)

        spec = [(0, 2, 340), (1, 2, 400), (1, 3, 245), (0, 1, 540)]  # (0=core/1=nos, depth, rounds)
        sds = (31, 47, 89, 97)
        self.boost = []
        for idx_b, (which, d, r) in enumerate(spec):
            if self.quick and idx_b >= 2:
                continue
            Xb = Xcore if which == 0 else Xnos
            self.boost.append(((which, Xb.columns.tolist()),
                               XGBCoxRisk(rounds=int(r * (0.6 if self.quick else 1.0)), depth=d,
                                          seed=sds[idx_b], mcw=8.0, reg_lambda=8.0, eta=0.02).fit(Xb, T, E)))
        self.trees = MartingaleETM(n_estimators=220 if self.quick else 450, leaf=12, mf=0.18, seed=73, flags=True, clip_q=False).fit(Xcore, T, E)
        self.small = XGBCoxRisk(rounds=200 if self.quick else 300, depth=2, seed=57, mcw=5.0, reg_lambda=5.0, eta=0.02).fit(Xclin, T, E)
        self._core_cols, self._nos_cols, self._clin_cols = self.core, self.nos, self.clin
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xcore = X[self._core_cols]
        Xnos = X[self._nos_cols]
        Xclin = X[self._clin_cols]
        r_ridge = rk01(self.ridge.predict(Xcore))
        r_xgb0 = rk01(self.xgb0.predict(Xnos))
        r_et0 = rk01(self.et0.predict(Xcore))
        base_pred = (r_ridge + r_xgb0 + r_et0) / 3.0
        b_list = [rk01(m.predict(Xcore if info[0] == 0 else Xnos)) for info, m in self.boost]
        bag = np.mean(b_list, axis=0)
        r_trees = rk01(self.trees.predict(Xcore))
        dom = 0.23 * r_ridge + 0.47 * (0.25 * r_xgb0 + 0.75 * bag) + 0.30 * (0.55 * r_et0 + 0.45 * r_trees)
        old = 0.65 * base_pred + 0.35 * dom
        return 0.78 * old + 0.22 * rk01(self.small.predict(Xclin))


class FirstEnsembleRecipe:
    """prvsiyan 'first version' trio: CoxRidge(CORE1) + XGBCox(NOSCHED1) + ETMart(CORE1).

    Reported on the real public trial half (~120 patients) at C ≈ 0.76 by the author of
    the public notebook (quoted in Mohsen's public EXPERIMENTS.md).
    """

    SPARSE_PREF = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")

    def __init__(self, quick: bool = False):
        self.quick = quick

    def fit(self, X: pd.DataFrame, T, E):
        from .recipes import usable_v1_columns

        keep1 = usable_v1_columns(X)
        if not keep1:
            keep1 = list(X.columns[:100])
        self.core = [c for c in keep1 if not c.startswith("n_") and not c.startswith(self.SPARSE_PREF)]
        self.nos = [c for c in keep1 if not c.startswith("n_")]
        if not self.core:
            self.core = keep1
        if not self.nos:
            self.nos = keep1
        Xcore, Xnos = X[self.core], X[self.nos]
        self.ridge = CoxBreslowRG(l2=1.0, rank_gauss=False, flags=True, clip_q=True, zclip=None, maxiter=500).fit(Xcore, T, E)
        self.xgb = XGBCoxRisk(
            rounds=200 if self.quick else 400, depth=2, seed=11, mcw=5.0, reg_lambda=5.0,
            eta=0.02, subsample=0.8, colsample_bytree=None, colsample_bynode=0.5,
        ).fit(Xnos, T, E)
        self.et = MartingaleETM(
            n_estimators=250 if self.quick else 500, leaf=20, mf=0.3, seed=0, flags=True, clip_q=False
        ).fit(Xcore, T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xcore, Xnos = X[self.core], X[self.nos]
        return (rk01(self.ridge.predict(Xcore)) + rk01(self.xgb.predict(Xnos)) + rk01(self.et.predict(Xcore))) / 3.0
