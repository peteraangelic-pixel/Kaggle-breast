#!/usr/bin/env python3
"""Parity tests: Rust/Rayon FFI kernels vs pure NumPy/SciPy fallback (NBC_DISABLE_NATIVE=1).

Uses only synthetic random numbers generated in memory (zero competition data, zero
patient IDs, zero network access).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from novartis import native, rankers  # noqa: E402
from novartis.metric import harrell_c, harrell_c_batch, _harrell_c_numpy  # noqa: E402
from novartis.rankers import (  # noqa: E402
    ScalePrep, CoxBreslowRG, PolyPairRG, KernelPairM, LinearPairM, SplinePairM,
    PairElasticNetM, _cox_nll_grad, _pairs,
)


def corr(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def make_data(n_tr: int = 210, n_te: int = 130, p: int = 72, seed: int = 12345):
    rng = np.random.default_rng(seed)
    curve_names = sorted(SplinePairM.CURVES)
    cols = curve_names + [f"f_{j}" for j in range(len(curve_names), p)]
    Xtr = rng.standard_t(df=3, size=(n_tr, p))
    Xte = rng.standard_t(df=3, size=(n_te, p)) * 1.4 + 0.3
    # Add discrete heavy-tie columns (many equal values -> searchsorted ties test) and constants.
    for j in (5, 11, 27):
        Xtr[:, j] = np.round(Xtr[:, j] * 2) / 2.0
        Xte[:, j] = np.round(Xte[:, j] * 2) / 2.0
    Xtr[:, p - 1] = 7.0  # constant column -> sd -> 1, no RG
    Xte[:, p - 1] = 7.0
    # Missingness > 5% in some columns, exact 0 in others.
    mask_tr = rng.random((n_tr, p)) < np.linspace(0.0, 0.35, p)[None, :]
    mask_te = rng.random((n_te, p)) < np.linspace(0.0, 0.35, p)[None, :]
    Xtr[mask_tr] = np.nan
    Xte[mask_te] = np.nan
    cols_df_tr = pd.DataFrame(Xtr, columns=cols)
    cols_df_te = pd.DataFrame(Xte, columns=cols)
    # Survival times with ties and censoring.
    Ttr = np.round(np.exp(rng.normal(5.6, 0.5, n_tr))) + 100.0
    Etr = rng.integers(0, 2, n_tr)
    return cols_df_tr, cols_df_te, Ttr, Etr


def test_harrell_c():
    rng = np.random.default_rng(77)
    for trial in range(80):
        n = int(rng.integers(5, 400))
        t = rng.integers(1, 25, size=n).astype(np.float64) * rng.choice([1.0, 2.5, 10.0])
        e = rng.integers(0, 2, size=n)
        r = rng.integers(-30, 30, size=n).astype(np.float64) / rng.choice([1.0, 5.0])
        if trial % 10 == 0:
            t[rng.integers(0, n)] = np.nan
            r[rng.integers(0, n)] = np.nan
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        c_py = harrell_c(t, e, r)
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        c_rs = harrell_c(t, e, r)
        ref = _harrell_c_numpy(t, e, r)
        assert np.isnan(c_rs) == np.isnan(ref), f"trial={trial} nan mismatch {c_rs} vs {ref}"
        if not np.isnan(ref):
            assert abs(c_rs - ref) < 1e-13, f"trial={trial} harrell_c diff {c_rs - ref}"
        # Batch path
        rmat = np.vstack([r, r * 2.0, rng.normal(size=n)])
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        b_py = np.array([_harrell_c_numpy(t, e, row) for row in rmat])
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        b_rs = harrell_c_batch(t, e, rmat)
        for x, y in zip(b_py, b_rs):
            assert (np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-13
    print("[ok] harrell_c (80 random tie/censoring slices + batch)")


def test_pairs():
    rng = np.random.default_rng(91)
    for _ in range(30):
        n = 120
        t = rng.integers(1, 30, size=n).astype(np.float64)
        e = rng.integers(0, 2, size=n)
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        ip, jp = _pairs(t, e)
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        ir, jr = _pairs(t, e)
        assert np.array_equal(ip, ir) and np.array_equal(jp, jr)
    print("[ok] _pairs exact row-major pair order (native int64 arrays)")


def test_scaleprep():
    Xtr, Xte, _, _ = make_data()
    configs = [
        dict(rank_gauss=True, flags=True, clip_q=True, zclip=None),
        dict(rank_gauss=True, flags=False, clip_q=True, zclip=4.0),
        dict(rank_gauss=False, flags=True, clip_q=False, zclip=5.0),
        dict(rank_gauss=True, flags=True, clip_q=False, zclip=None),
        dict(rank_gauss=False, flags=False, clip_q=True, zclip=None),
    ]
    max_diff = 0.0
    for cfg in configs:
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        pp = ScalePrep(**cfg).fit(Xtr)
        Zp_tr, Zp_te = pp.transform(Xtr), pp.transform(Xte)
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        native.set_num_threads(2)
        pr = ScalePrep(**cfg).fit(Xtr)
        Zr_tr, Zr_te = pr.transform(Xtr), pr.transform(Xte)
        assert pp._np_pack is None, "expected python fit to not use native pack"
        assert pr._np_pack is not None, "expected native pack in ScalePrep fit"
        assert pp.fl == pr.fl, f"fl mismatch {pp.fl} vs {pr.fl}"
        assert sorted(pp.rg.keys()) == sorted(pr.rg.keys()), "rg keys mismatch"
        assert len(Zr_tr.shape) == 2 and Zr_tr.shape[1] == Zp_tr.shape[1] == len(pr.mu)
        for a, b in ((Zp_tr, Zr_tr), (Zp_te, Zr_te)):
            d = float(np.max(np.abs(a - b)))
            max_diff = max(max_diff, d)
            assert d < 1e-10, f"ScalePrep {cfg} max diff {d}"
        # Extrapolated extreme test points (searchsorted boundary indices 0 and 2*n_tr).
        Xext = Xte.copy().iloc[:5]
        Xext.iloc[0, :] = -1e8
        Xext.iloc[1, :] = 1e8
        Zpe, Zre = pp.transform(Xext), pr.transform(Xext)
        assert float(np.max(np.abs(Zpe - Zre))) < 1e-10
    print(f"[ok] ScalePrep 5 configs train/test/extreme (max abs diff {max_diff:.3g})")


def test_cox_kernel_and_model():
    Xtr, Xte, Ttr, Etr = make_data()
    t = np.asarray(Ttr, float)
    e = np.asarray(Etr, float)
    rng = np.random.default_rng(7)
    for l1, l2, rg, zclip in ((0.0, 1.5, True, None), (0.027, 0.003, False, 5.0), (0.08, 0.4, True, 3.0)):
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        prep_py = ScalePrep(rank_gauss=rg, flags=False, clip_q=True, zclip=zclip).fit(Xtr)
        Zp = prep_py.transform(Xtr)
        o = np.argsort(-t, kind="stable")
        Zo = np.ascontiguousarray(Zp[o])
        eo = e[o]
        to = t[o]
        n = len(to)
        end = np.searchsorted(-to, -to, side="right") - 1
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        native.set_num_threads(2)
        prep_rs = ScalePrep(rank_gauss=rg, flags=False, clip_q=True, zclip=zclip).fit(Xtr)
        Zr = prep_rs.transform(Xtr)
        assert np.max(np.abs(Zr - Zp)) < 1e-10
        zo_rs = np.ascontiguousarray(Zo, dtype=np.float64)
        fn = native.cox_loss_grad_fn(zo_rs, np.ascontiguousarray(zo_rs.T), eo, end.astype(np.uint32), l2, l1)
        assert fn is not None
        for k in range(5):
            beta = rng.normal(0, 0.15, size=Zo.shape[1])
            lp, gp = _cox_nll_grad(beta, Zo, eo, end, n, l2, l1)
            lr, gr = fn(beta)
            assert abs(lp - lr) < 1e-9 * max(1.0, abs(lp)), f"cox loss diff {abs(lp-lr)}"
            assert np.max(np.abs(gp - gr)) < 1e-8, f"cox grad diff {np.max(np.abs(gp-gr))}"

    models = [
        lambda: CoxBreslowRG(l2=1.5, rank_gauss=True, clip_q=True, zclip=None, maxiter=300),
        lambda: CoxBreslowRG(l2=0.03 * 0.1, l1=0.03 * 0.9, rank_gauss=False, clip_q=False, zclip=5.0, maxiter=300),
    ]
    for fac in models:
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        m_py = fac().fit(Xtr, Ttr, Etr)
        p_py = m_py.predict(Xte)
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        m_rs = fac().fit(Xtr, Ttr, Etr)
        p_rs = m_rs.predict(Xte)
        c = corr(p_py, p_rs)
        print(f"  CoxBreslowRG corr={c:.8f} max_abs_diff={np.max(np.abs(p_py-p_rs)):.4g}")
        assert c > 0.9999
    print("[ok] Cox loss+grad kernel exact & CoxBreslowRG model parity")


def _ref_linear_obj(Z, i, j, l2):
    n = Z.shape[0]
    m = max(len(i), 1)

    def obj(w):
        s = np.clip(Z @ w, -30.0, 30.0)
        d = s[j] - s[i]
        g = expit(d) / m
        ng = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
        return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * (w @ w)), Z.T @ ng + l2 * w

    return obj


def test_linear_pair():
    Xtr, Xte, Ttr, Etr = make_data(n_tr=300, p=90)
    t, e = np.asarray(Ttr, float), np.asarray(Etr, int)
    os.environ["NBC_DISABLE_NATIVE"] = "1"
    pp = ScalePrep(rank_gauss=False, flags=False, clip_q=True, zclip=None).fit(Xtr)
    Z = pp.transform(Xtr)
    i, j = _pairs(t, e)
    l2 = 0.75
    os.environ.pop("NBC_DISABLE_NATIVE", None)
    Zc = np.ascontiguousarray(Z, dtype=np.float64)
    fn = native.linear_pair_fn(Zc, np.ascontiguousarray(Zc.T), i.astype(np.uint32), j.astype(np.uint32), l2)
    ref = _ref_linear_obj(Z, i, j, l2)
    rng = np.random.default_rng(11)
    for scale in (0.05, 2.0, 20.0):
        for _ in range(4):
            w = rng.normal(0, scale, size=Z.shape[1])
            lp, gp = ref(w)
            lr, gr = fn(w)
            assert abs(lp - lr) < 1e-10 * max(1.0, abs(lp)), f"linear loss diff {lp-lr}"
            assert np.max(np.abs(gp - gr)) < 1e-7, f"linear grad diff {np.max(np.abs(gp-gr))}"

    models = [
        lambda: LinearPairM(l2=0.75),
        lambda: SplinePairM(l2=2.0),
        lambda: PairElasticNetM(l1=0.002, l2=3.0, max_iter=200),
    ]
    for fac in models:
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        m_py = fac().fit(Xtr, Ttr, Etr)
        p_py = m_py.predict(Xte)
        w_py = m_py.w
        os.environ.pop("NBC_DISABLE_NATIVE", None)
        m_rs = fac().fit(Xtr, Ttr, Etr)
        p_rs = m_rs.predict(Xte)
        c = corr(p_py, p_rs)
        wd = float(np.max(np.abs(w_py - m_rs.w)))
        print(f"  {type(m_rs).__name__} corr={c:.10f} w_max_diff={wd:.3g}")
        assert c > 0.9999
        if isinstance(m_rs, PairElasticNetM):
            assert wd < 1e-7, f"deterministic FISTA w diff too big: {wd}"
    print("[ok] Linear pair kernel + LinearPairM / SplinePairM / PairElasticNetM parity")


def test_kernel_pair():
    from contextlib import contextmanager

    @contextmanager
    def native_state(on: bool):
        if on:
            os.environ.pop("NBC_DISABLE_NATIVE", None)
        else:
            os.environ["NBC_DISABLE_NATIVE"] = "1"
        try:
            yield
        finally:
            os.environ.pop("NBC_DISABLE_NATIVE", None)

    Xtr, Xte, Ttr, Etr = make_data(n_tr=260, p=70)
    t, e = np.asarray(Ttr, float), np.asarray(Etr, int)
    rng = np.random.default_rng(23)
    with native_state(False):
        t_int, e_int = np.asarray(Ttr, float), np.asarray(Etr, int)
        i0, j0 = _pairs(t_int, e_int)

    # --- PolyPairRG (weighted pairs, do_clip=True, RKHS penalty 0.5*l2*a@clip(Ka)) ---
    with native_state(False):
        prep = ScalePrep(rank_gauss=True, flags=False, clip_q=True, zclip=None).fit(Xtr)
    Z = prep.transform(Xtr)
    L = Z @ Z.T / Z.shape[1]
    K = L + 0.30 * (L * L)
    i, j = i0, j0
    n = len(t)
    w = np.maximum(np.log(np.maximum(t[j], 1.0) / np.maximum(t[i], 1.0)), 1e-3) ** 0.35
    w = w / max(w.sum(), 1e-12)
    l2 = 0.015

    def ref_poly(a):
        s = np.clip(K @ a, -30.0, 30.0)
        d = s[j] - s[i]
        val = float(np.sum(w * np.logaddexp(0.0, d)) + 0.5 * l2 * float(a @ s))
        g = w * expit(d)
        ds = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
        return val, K @ ds + l2 * s

    fn = native.kernel_pair_fn(K, i.astype(np.uint32), j.astype(np.uint32), wts=w, do_clip=True, l2=l2)
    assert fn is not None
    for sc in (0.01, 1.0, 20.0):
        for _ in range(5):
            a = rng.normal(0, sc, size=n)
            lp, gp = ref_poly(a)
            lr, gr = fn(a)
            assert abs(lp - lr) <= 1e-9 * max(1.0, abs(lp)), f"poly loss diff {abs(lp-lr)}"
            assert np.max(np.abs(gp - gr)) < 1e-8, f"poly grad diff {np.max(np.abs(gp-gr))}"

    for alpha in (0.0, 0.35):
        with native_state(False):
            mp = PolyPairRG(l2=0.015, c_poly=0.30, alpha=alpha).fit(Xtr, Ttr, Etr)
        with native_state(True):
            native.set_num_threads(2)
            mr = PolyPairRG(l2=0.015, c_poly=0.30, alpha=alpha).fit(Xtr, Ttr, Etr)
        c = corr(mp.predict(Xte), mr.predict(Xte))
        print(f"  PolyPairRG(alpha={alpha}) corr={c:.10f}")
        assert c > 0.9999

    # --- KernelPairM (unweighted mean loss, do_clip=False) ---
    with native_state(False):
        prep_k = ScalePrep(rank_gauss=False, flags=False, clip_q=True, zclip=4.0).fit(Xtr)
    Zk = prep_k.transform(Xtr)
    Lk = Zk @ Zk.T / Zk.shape[1]
    Kk = Lk + 0.3 * Lk * Lk
    m = max(len(i), 1)

    def ref_kernel(a):
        s = Kk @ a
        d = s[j] - s[i]
        g = expit(d) / m
        ds = np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)
        return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * float(a @ s)), Kk @ ds + l2 * s

    fnk = native.kernel_pair_fn(Kk, i.astype(np.uint32), j.astype(np.uint32), wts=None, do_clip=False, l2=0.015)
    assert fnk is not None
    for sc in (0.01, 1.0, 20.0):
        for _ in range(5):
            a = rng.normal(0, sc, size=n)
            lp, gp = ref_kernel(a)
            lr, gr = fnk(a)
            assert abs(lp - lr) <= 1e-9 * max(1.0, abs(lp)), f"kpair loss diff {abs(lp-lr)}"
            assert np.max(np.abs(gp - gr)) < 1e-8, f"kpair grad diff {np.max(np.abs(gp-gr))}"

    with native_state(False):
        mp_k = KernelPairM(g=0.3, l2=0.015).fit(Xtr, Ttr, Etr)
    with native_state(True):
        mr_k = KernelPairM(g=0.3, l2=0.015).fit(Xtr, Ttr, Etr)
    c = corr(mp_k.predict(Xte), mr_k.predict(Xte))
    print(f"  KernelPairM corr={c:.10f}")
    assert c > 0.9999
    print("[ok] Kernel pair closures exact (incl. ±30 clipping & alpha weights) & models")


def test_pair_vec():
    rng = np.random.default_rng(5)
    n = 1000
    t = rng.integers(1, 200, size=n).astype(float)
    e = rng.integers(0, 2, size=n)
    i, j = _pairs(t, e)
    fn = native.pair_vec_fn(n, i, j)
    assert fn is not None
    for sc in (0.01, 1.0, 50.0):
        for _ in range(10):
            v = rng.normal(0, sc, size=n)
            d = v[j] - v[i]
            p = expit(d)
            l_ref = np.logaddexp(0, d).mean()
            g_ref = (np.bincount(j, p, n) - np.bincount(i, p, n)) / len(i)
            l_rs, g_rs = fn(v)
            assert abs(l_ref - l_rs) < 1e-11 * max(1.0, abs(l_ref))
            assert np.max(np.abs(g_ref - g_rs)) < 1e-12
    print("[ok] nb_pair_obj_vec matches NumPy expit/logaddexp/bincount to <1e-12")


def main() -> int:
    os.environ["NBC_DISABLE_NATIVE"] = "1"
    assert not native.available(), "NBC_DISABLE_NATIVE=1 must force native.available()==False"
    os.environ.pop("NBC_DISABLE_NATIVE", None)
    assert native.available(), f"Expected native .so to load! backend_info={native.backend_info()['load_error']}"
    # Switch back to 1 off-state toggles works both ways now.
    os.environ["NBC_DISABLE_NATIVE"] = "1"
    assert not native.available()
    os.environ.pop("NBC_DISABLE_NATIVE", None)
    assert native.available()
    print("[ok] native.available() dynamic NBC_DISABLE_NATIVE toggle")

    test_harrell_c()
    test_pairs()
    test_scaleprep()
    test_cox_kernel_and_model()
    test_linear_pair()
    test_kernel_pair()
    test_pair_vec()
    os.environ.pop("NBC_DISABLE_NATIVE", None)
    print("ALL NATIVE PARITY TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
