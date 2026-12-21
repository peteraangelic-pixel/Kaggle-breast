#!/usr/bin/env python3
"""Synthetic microbenchmarks on INVENTED data only (no competition data, no secrets).

Reproduces the exact workload from Codex `perf_native.py` (n=1146, models=32; plus
models=256 for context) and compares:
  * pure Python loops, NumPy, warmed multiprocessing pools (spawn),
  * Codex's C quadratic FFI (`metric.c`) and Codex's Rust FFI (`native_lib.rs`),
  * our Rust/Rayon FFI (`nb_harrell_c_batch` via `src/novartis/native.py`).
Also benchmarks pair logistic loss+grad (Codex `day99_pair` vs NumPy vs our `nb_pair_obj_vec`)
and full linear pair loss+grad including matrix-vector products.

Writes aggregate numbers to a JSON file (--out).
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Match Codex microbenchmark environment (1 BLAS thread inside NumPy/SciPy).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
CODEX_DIR = REPO / "experiments" / "codex_day99"
if CODEX_DIR.is_dir():
    sys.path.insert(0, str(CODEX_DIR))

from novartis import native  # noqa: E402

F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
U32 = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")


def _input_data(n, models):
    rng = np.random.default_rng(20261221)
    return (rng.integers(100, 2100, n).astype(float),
            rng.integers(0, 2, n).astype(float),
            rng.integers(-300, 301, (models, n)).astype(float) / 100.0)


def _py_metric(args):
    t, e, r = args
    t, e, r = t.tolist(), e.tolist(), r.tolist()
    points = pairs = 0
    for a, (ta, ea, ra) in enumerate(zip(t, e, r)):
        if ea:
            for tb, eb, rb in zip(t, e, r):
                if ta < tb or (ta == tb and not eb):
                    pairs += 1
                    points += 2 * (ra > rb) + (ra == rb)
    return points / (2 * pairs)


def _numpy_metric(args):
    t, e, r = args
    i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0))))
    return ((r[i] > r[j]) + .5 * (r[i] == r[j])).mean()


try:
    import perf_native as _pn
    input_data = _pn.input_data
    py_metric = _pn.py_metric
    numpy_metric = _pn.numpy_metric
    PERF_NATIVE_MODULE = True
except Exception:
    input_data = _input_data
    py_metric = _py_metric
    numpy_metric = _numpy_metric
    PERF_NATIVE_MODULE = False


def _timer(fn):
    t0 = time.perf_counter()
    v = fn()
    return time.perf_counter() - t0, v


class CodexBins:
    """Compile Codex's exact `metric.c` and `native_lib.rs` once into a private temp dir."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="codex_bins_")
        os.chmod(self.tmp, 0o700)
        self.ok = (CODEX_DIR / "metric.c").is_file() and (CODEX_DIR / "native_lib.rs").is_file()
        self.c_metric = None
        self.r_metric = None
        self.r_pair = None
        if not self.ok:
            return
        cso = Path(self.tmp) / "metric.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(CODEX_DIR / "metric.c"), "-o", str(cso)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clib = ct.CDLL(str(cso)).cindex_many
        clib.argtypes = [ct.c_int, ct.c_int, F64, F64, F64, F64]
        clib.restype = None
        self.c_metric = clib

        proj = Path(self.tmp) / "codex_native"
        (proj / "src").mkdir(parents=True, exist_ok=True)
        (proj / "src" / "lib.rs").write_text(
            (CODEX_DIR / "native_lib.rs").read_text(encoding="utf-8"), encoding="utf-8")
        (proj / "Cargo.toml").write_text(
            '[package]\nname = "day99_native"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[lib]\nname = "day99_native"\ncrate-type = ["cdylib"]\n\n'
            '[dependencies]\nrayon = "1"\n\n'
            '[profile.release]\nopt-level = 3\ncodegen-units = 1\n',
            encoding="utf-8",
        )
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(proj / "Cargo.toml")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600,
        )
        rlib = ct.CDLL(str(proj / "target" / "release" / "libday99_native.so"))
        fm = rlib.day99_metric
        fm.argtypes = [ct.c_size_t, ct.c_size_t, F64, F64, F64, F64]
        fm.restype = None
        self.r_metric = fm
        fp = rlib.day99_pair
        fp.argtypes = [ct.c_size_t, ct.c_size_t, F64, U32, U32, F64]
        fp.restype = ct.c_double
        self.r_pair = fp

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def _hardware_meta() -> dict:
    try:
        n_aff = int(len(os.sched_getaffinity(0)))
    except Exception:
        n_aff = int(os.cpu_count() or 1)
    model_name = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                model_name = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_count_os_cpu_count": int(os.cpu_count() or 1),
        "nproc_sched_getaffinity": n_aff,
        "cpu_model_name": model_name,
    }


def bench_metric_workload(n: int, models: int, workers: int, rayon_threads: int,
                          bins: CodexBins, run_slow_py: bool = True) -> dict:
    t, e, r = input_data(n, models)
    r = np.ascontiguousarray(r, dtype=np.float64)
    args = list(zip([t] * models, [e] * models, r))
    expected = np.array([numpy_metric(a) for a in args])
    res: dict = {"n": n, "models": models, "workers": workers, "rayon_threads": rayon_threads,
                 "timings_s": {}, "speedup_vs_py_loop": {}, "speedup_vs_numpy": {}}

    def record(name, elapsed, y):
        y = np.asarray(y)
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-14)
        res["timings_s"][name] = round(float(elapsed), 6)

    if run_slow_py:
        ts = []
        nrep = 3 if n <= 1200 and models <= 32 else 1
        for _ in range(nrep):
            dt, y = _timer(lambda: [py_metric(a) for a in args])
            ts.append(dt)
        record("Python loops", float(np.median(ts)), y)

    ts = []
    for _ in range(3):
        dt, y = _timer(lambda: [numpy_metric(a) for a in args])
        ts.append(dt)
    record("NumPy", float(np.median(ts)), y)

    with mp.get_context("spawn").Pool(max(1, int(workers))) as pool:
        pool.map(abs, range(max(1, int(workers)) * 4), chunksize=1)
        if run_slow_py:
            ts = []
            for _ in range(3 if models <= 32 else 1):
                dt, y = _timer(lambda: pool.map(py_metric, args))
                ts.append(dt)
            record("Python pool (warmed)", float(np.median(ts)), y)
        ts = []
        for _ in range(5):
            dt, y = _timer(lambda: pool.map(numpy_metric, args))
            ts.append(dt)
        record("NumPy pool (warmed)", float(np.median(ts)), y)

    if bins.ok:
        out = np.empty(models)

        def c_run():
            bins.c_metric(n, models, t, e, r, out)
            return out.copy()

        ts = []
        for _ in range(5):
            dt, y = _timer(c_run)
            ts.append(dt)
        record("C quadratic FFI", float(np.median(ts)), y)

        def cr_run():
            bins.r_metric(n, models, t, e, r, out)
            return out.copy()

        cr_run()  # warm Rayon global pool
        ts = []
        for _ in range(15):
            dt, y = _timer(cr_run)
            ts.append(dt)
        record("Codex Rust day99_metric", float(np.median(ts)), y)

    # Our Rust nb_harrell_c_batch
    assert native.available(), "Native Rust .so must be loaded for microbenchmark"
    native.set_num_threads(rayon_threads)
    out1 = native.harrell_c_many(t, e, r)
    np.testing.assert_allclose(out1, expected, rtol=0, atol=1e-14)
    ts = []
    for _ in range(15):
        dt, y = _timer(lambda: native.harrell_c_many(t, e, r))
        ts.append(dt)
    record(f"Our Rust nb_harrell_c_batch ({rayon_threads} threads)", float(np.median(ts)), y)

    native.set_num_threads(1)
    ts = []
    for _ in range(15):
        dt, y = _timer(lambda: native.harrell_c_many(t, e, r))
        ts.append(dt)
    record("Our Rust nb_harrell_c_batch (1 thread)", float(np.median(ts)), y)

    py_t = res["timings_s"].get("Python loops")
    np_t = res["timings_s"]["NumPy"]
    for k, v in res["timings_s"].items():
        if py_t:
            res["speedup_vs_py_loop"][k] = round(py_t / v, 2)
        res["speedup_vs_numpy"][k] = round(np_t / v, 2)
    return res


def bench_pair(rayon_threads: int, bins: CodexBins) -> dict:
    t, e, r_arr = input_data(1146, 32)
    r_arr = np.ascontiguousarray(r_arr, dtype=np.float64)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    i, j = np.nonzero(ok & (e[:, None] == 1))
    ii, jj = i.astype(np.uint32), j.astype(np.uint32)

    def ref_clean(v):
        d = v[j] - v[i]
        p = expit(d)
        return np.logaddexp(0, d).mean(), (np.bincount(j, p, len(v)) - np.bincount(i, p, len(v))) / len(i)

    results = {}
    ts = []
    for _ in range(7):
        t0 = time.perf_counter()
        for v in r_arr:
            ref_clean(v)
        ts.append(time.perf_counter() - t0)
    results["NumPy pair loss+grad (32 vectors, n=1146)"] = round(float(np.median(ts)), 6)

    if bins.ok:
        def cday(v):
            vc = np.ascontiguousarray(v, dtype=np.float64)
            g = np.empty(len(v))
            loss = bins.r_pair(len(vc), len(ii), vc, ii, jj, g)
            return loss, g

        for v in (r_arr[0], r_arr[1] * 1000.0, np.zeros(1146)):
            a0, ga0 = ref_clean(v)
            b0, gb0 = cday(v)
            np.testing.assert_allclose(b0, a0, rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(gb0, ga0, rtol=1e-10, atol=1e-12)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            for v in r_arr:
                cday(v)
            ts.append(time.perf_counter() - t0)
        results["Codex Rust day99_pair (32 vectors, n=1146)"] = round(float(np.median(ts)), 6)

    native.set_num_threads(rayon_threads)
    ours = native.pair_vec_fn(1146, ii, jj)
    for v in (r_arr[0], r_arr[1] * 1000.0, np.zeros(1146)):
        a0, ga0 = ref_clean(v)
        b0, gb0 = ours(v)
        np.testing.assert_allclose(b0, a0, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(gb0, ga0, rtol=1e-10, atol=1e-11)
    ts = []
    for _ in range(15):
        t0 = time.perf_counter()
        for v in r_arr:
            ours(v)
        ts.append(time.perf_counter() - t0)
    results[f"Our Rust nb_pair_obj_vec ({rayon_threads} threads) (32 vectors)"] = round(float(np.median(ts)), 6)

    # Full linear pair objective (with Z @ w and Z.T @ ds) on 1146x300 matrix.
    rng = np.random.default_rng(77)
    Z = np.ascontiguousarray(rng.normal(size=(1146, 300)), dtype=np.float64)
    Zt = np.ascontiguousarray(Z.T)
    l2 = 0.2
    m2 = max(len(i), 1)

    def numpy_full(w):
        s = np.clip(Z @ w, -30.0, 30.0)
        d = s[j] - s[i]
        g = expit(d) / m2
        ng = np.bincount(j, g, minlength=1146) - np.bincount(i, g, minlength=1146)
        return float(np.logaddexp(0.0, d).mean() + 0.5 * l2 * float(w @ w)), Z.T @ ng + l2 * w

    w_list = [rng.normal(0, 0.05, size=300) for _ in range(40)]
    ours_full = native.linear_pair_fn(Z, Zt, ii, jj, l2)
    lp, gp = ours_full(w_list[0])
    ref0 = numpy_full(w_list[0])
    np.testing.assert_allclose(lp, ref0[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gp, ref0[1], rtol=1e-8, atol=1e-8)

    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        for w in w_list:
            numpy_full(w)
        ts.append(time.perf_counter() - t0)
    results["Full linear pair NumPy (40 w on 1146x300, BLAS=1)"] = round(float(np.median(ts)), 6)

    native.set_num_threads(1)
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        for w in w_list:
            ours_full(w)
        ts.append(time.perf_counter() - t0)
    results["Full linear pair Our Rust 1 thread (40 w on 1146x300)"] = round(float(np.median(ts)), 6)

    native.set_num_threads(rayon_threads)
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        for w in w_list:
            ours_full(w)
        ts.append(time.perf_counter() - t0)
    results[f"Full linear pair Our Rust {rayon_threads} threads (40 w on 1146x300)"] = round(float(np.median(ts)), 6)
    return results


def bench_our_kernels(rayon_threads: int) -> dict:
    """Like-for-like synthetic benchmarks of our own pipeline hot spots (NumPy vs our Rust).

    100% synthetic random matrices (no files, no competition data). Compares the exact
    same ScalePrep settings / Cox partial likelihood / PairElasticNet FISTA iterations,
    first forcing `NBC_DISABLE_NATIVE=1` (pure NumPy/SciPy baseline) then native on.
    BLAS stays pinned to 1 thread so NumPy is not penalized by oversubscription.
    """
    import pandas as pd
    from scipy.special import expit as expit_local
    from novartis import rankers

    rng = np.random.default_rng(314159)
    n_tr, n_te, p = 916, 920, 155
    Xtr_a = rng.standard_t(4, size=(n_tr, p))
    Xte_a = rng.standard_t(4, size=(n_te, p)) * 1.2
    for j in range(0, p, 3):
        Xtr_a[:, j] = np.round(np.exp(np.clip(Xtr_a[:, j], -4, 4)) % 12)
        Xte_a[:, j] = np.round(np.exp(np.clip(Xte_a[:, j], -4, 4)) % 12)
    miss_p = np.linspace(0.0, 0.22, p)
    Xtr_a[rng.random((n_tr, p)) < miss_p[None, :]] = np.nan
    Xte_a[rng.random((n_te, p)) < miss_p[None, :]] = np.nan
    cols = [f"synthetic_col_{j:03d}" for j in range(p)]
    Xtr = pd.DataFrame(Xtr_a, columns=cols)
    Xte = pd.DataFrame(Xte_a, columns=cols)
    t_surv = np.round(np.exp(rng.normal(5.4, 0.5, size=n_tr))) + 100.0
    e_surv = (rng.random(n_tr) < 0.55).astype(int)

    out = {"shape_train": [n_tr, p], "shape_transform": [n_te, p]}
    assert native.available()

    prep_cfgs = [
        dict(rank_gauss=True, flags=True, clip_q=True, zclip=None),
        dict(rank_gauss=True, flags=False, clip_q=True, zclip=4.0),
        dict(rank_gauss=False, flags=True, clip_q=True, zclip=None),
    ]
    prep_res = []
    for cfg in prep_cfgs:
        os.environ["NBC_DISABLE_NATIVE"] = "1"
        pp = rankers.ScalePrep(**cfg).fit(Xtr)
        t0 = time.perf_counter()
        for _ in range(5):
            pp.fit(Xtr)
        fit_py = (time.perf_counter() - t0) / 5.0
        t0 = time.perf_counter()
        for _ in range(10):
            Zp = pp.transform(Xte)
        tr_py = (time.perf_counter() - t0) / 10.0

        os.environ.pop("NBC_DISABLE_NATIVE", None)
        native.set_num_threads(1)
        pr1 = rankers.ScalePrep(**cfg).fit(Xtr)
        t0 = time.perf_counter()
        for _ in range(5):
            pr1.fit(Xtr)
        fit_r1 = (time.perf_counter() - t0) / 5.0
        t0 = time.perf_counter()
        for _ in range(20):
            Zr1 = pr1.transform(Xte)
        tr_r1 = (time.perf_counter() - t0) / 20.0
        np.testing.assert_allclose(Zr1, Zp, rtol=0, atol=1e-10)

        native.set_num_threads(rayon_threads)
        prN = rankers.ScalePrep(**cfg).fit(Xtr)
        t0 = time.perf_counter()
        for _ in range(5):
            prN.fit(Xtr)
        fit_rN = (time.perf_counter() - t0) / 5.0
        t0 = time.perf_counter()
        for _ in range(20):
            ZrN = prN.transform(Xte)
        tr_rN = (time.perf_counter() - t0) / 20.0
        np.testing.assert_allclose(ZrN, Zp, rtol=0, atol=1e-10)
        os.environ.pop("NBC_DISABLE_NATIVE", None)

        prep_res.append({
            "config": cfg,
            "numpy_fit_s": round(fit_py, 6), "rust_1_fit_s": round(fit_r1, 6),
            f"rust_{rayon_threads}_fit_s": round(fit_rN, 6),
            "fit_speedup_1_vs_numpy": round(fit_py / fit_r1, 2) if fit_r1 > 0 else None,
            f"fit_speedup_{rayon_threads}_vs_numpy": round(fit_py / fit_rN, 2) if fit_rN > 0 else None,
            "numpy_transform_s": round(tr_py, 6), "rust_1_transform_s": round(tr_r1, 6),
            f"rust_{rayon_threads}_transform_s": round(tr_rN, 6),
            "transform_speedup_1_vs_numpy": round(tr_py / tr_r1, 2) if tr_r1 > 0 else None,
            f"transform_speedup_{rayon_threads}_vs_numpy": round(tr_py / tr_rN, 2) if tr_rN > 0 else None,
            "max_abs_diff_vs_numpy": float(f"{float(np.max(np.abs(ZrN - Zp))):.2e}"),
        })
    out["scaleprep"] = prep_res

    # Cox Breslow loss + gradient evaluations (50 evaluations of 916 x 300 matrix, BLAS=1).
    rng2 = np.random.default_rng(271828)
    Zc = np.ascontiguousarray(rng2.normal(size=(916, 300)), dtype=np.float64)
    o = np.argsort(-t_surv[:916], kind="stable")
    Zo = Zc[o]
    eo = np.asarray(e_surv[:916], dtype=float)[o]
    to = t_surv[:916][o]
    end = np.searchsorted(-to, -to, side="right") - 1
    n_s = len(to)
    l2, l1 = 1.5, 0.01
    betas = [rng2.normal(0, 0.05, size=Zo.shape[1]) for _ in range(50)]
    native.set_num_threads(1)
    fn1 = native.cox_loss_grad_fn(Zo, np.ascontiguousarray(Zo.T), eo, end.astype(np.uint32), l2, l1)
    fn1(betas[0])
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        for b in betas:
            rankers._cox_nll_grad(b, Zo, eo, end, n_s, l2, l1)
        ts.append(time.perf_counter() - t0)
    cox_py = float(np.median(ts))
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        for b in betas:
            fn1(b)
        ts.append(time.perf_counter() - t0)
    cox_r1 = float(np.median(ts))
    out["cox_loss_grad_50_evals_916x300"] = {
        "numpy_s": round(cox_py, 6),
        "rust_1_s": round(cox_r1, 6),
        "rust_1_speedup_vs_numpy": round(cox_py / cox_r1, 2) if cox_r1 > 0 else None,
    }

    # PairElasticNet FISTA (200 iterations on ~50k pairs of a 916x155 matrix).
    Zf = np.ascontiguousarray(np.where(np.isfinite(Xtr_a), Xtr_a, 0.0), dtype=np.float64)
    Zft = np.ascontiguousarray(Zf.T)
    ok = (t_surv[:, None] < t_surv[None, :]) | ((t_surv[:, None] == t_surv[None, :]) & (e_surv[None, :] == 0))
    i, j = np.nonzero(ok & (e_surv[:, None] == 1))
    ii, jj = i.astype(np.uint32), j.astype(np.uint32)
    l1p, l2p = 0.002, 3.0
    step = 1.0 / (l2p + 0.5 * float((Zf * Zf).sum(axis=1).mean()) + 1e-6)
    m_p = max(len(i), 1)

    def fista_numpy():
        w = np.zeros(p)
        y = np.zeros(p)
        tk = 1.0
        for _ in range(200):
            s = np.clip(Zf @ y, -30.0, 30.0)
            g = expit_local(s[j] - s[i]) / m_p
            ng = np.bincount(j, g, minlength=n_tr) - np.bincount(i, g, minlength=n_tr)
            z_next = y - step * (Zf.T @ ng + l2p * y)
            w_next = np.sign(z_next) * np.maximum(np.abs(z_next) - step * l1p, 0.0)
            tk_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
            y = w_next + ((tk - 1.0) / tk_next) * (w_next - w)
            w, tk = w_next, tk_next
        return w

    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        w_py = fista_numpy()
        ts.append(time.perf_counter() - t0)
    fis_py = float(np.median(ts))

    native.set_num_threads(1)
    native.pairenet_fit(Zf, Zft, ii, jj, l1p, l2p, 200, step)  # warm
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        w_r1 = native.pairenet_fit(Zf, Zft, ii, jj, l1p, l2p, 200, step)
        ts.append(time.perf_counter() - t0)
    fis_r1 = float(np.median(ts))
    w_max_d = float(np.max(np.abs(w_r1 - w_py)))

    native.set_num_threads(rayon_threads)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        w_rN = native.pairenet_fit(Zf, Zft, ii, jj, l1p, l2p, 200, step)
        ts.append(time.perf_counter() - t0)
    fis_rN = float(np.median(ts))
    native.set_num_threads(1)
    out["fista_pairenet_200iter_916x155"] = {
        "num_pairs": int(len(i)),
        "numpy_s": round(fis_py, 6),
        "rust_1_s": round(fis_r1, 6),
        f"rust_{rayon_threads}_s": round(fis_rN, 6),
        "rust_1_speedup_vs_numpy": round(fis_py / fis_r1, 2) if fis_r1 > 0 else None,
        f"rust_{rayon_threads}_speedup_vs_numpy": round(fis_py / fis_rN, 2) if fis_rN > 0 else None,
        "w_max_abs_diff_vs_numpy": float(f"{w_max_d:.2e}"),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=None,
                    help="Rayon/pool workers for 'parallel' rows (default min(4, affinity CPUs)).")
    args = ap.parse_args()
    hw = _hardware_meta()
    default_threads = max(1, min(4, hw["nproc_sched_getaffinity"]))
    threads = max(1, int(args.threads)) if args.threads is not None else default_threads
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    os.environ["NBC_RUST_LIB"] = os.environ.get("NBC_RUST_LIB", "")
    if not os.environ["NBC_RUST_LIB"]:
        os.environ.pop("NBC_RUST_LIB", None)
    assert native.available(), f"Native .so not available: {native.backend_info()}"
    native.set_num_threads(threads)

    bins = CodexBins()
    try:
        report = {
            "meta": {
                "synthetic_data_only": True,
                "hardware": hw,
                "rayon_threads_for_parallel_rows": threads,
                "pool_workers_for_pool_rows": threads,
                "numpy_blas_threads_env": 1,
                "perf_native_imported_from_codex_dir": PERF_NATIVE_MODULE,
                "codex_reference_bins_built": bins.ok,
                "native_backend_loaded": native.available(),
            },
            "metric_workloads": [],
            "pair_workload": {},
            "our_kernels": {},
        }
        for (n, m, slow) in ((1146, 32, True), (1146, 256, True)):
            w = bench_metric_workload(n, m, workers=threads, rayon_threads=threads, bins=bins, run_slow_py=slow)
            report["metric_workloads"].append(w)
            print(f"[bench] metric n={n} models={m} (timings_s):", flush=True)
            for k, v in w["timings_s"].items():
                s_py = w["speedup_vs_py_loop"].get(k)
                s_np = w["speedup_vs_numpy"].get(k)
                print(f"  {k:42s}: {v:.6f}s | vs PyLoop {s_py}x | vs NumPy {s_np}x", flush=True)

        pw = bench_pair(threads, bins)
        report["pair_workload"] = pw
        print("[bench] pair workload:", flush=True)
        for k, v in pw.items():
            print(f"  {k:52s}: {v:.6f}s", flush=True)

        ok = bench_our_kernels(threads)
        report["our_kernels"] = ok
        print("[bench] our hot-spot kernels (ScalePrep / Cox loss+grad / FISTA):", flush=True)
        print(json.dumps(ok, indent=2), flush=True)
    finally:
        bins.cleanup()
        native.set_num_threads(1)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[bench] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
