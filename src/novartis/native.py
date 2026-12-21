"""ctypes bridge to the Rust + Rayon shared library (`novartis_rs`), with instant fallback.

When the library is unavailable (missing platform/architecture, `OSError` on load,
version mismatch, failed self-test) or when environment variable `NBC_DISABLE_NATIVE`
is set to `"1"`, every function here returns `None` (or False for `available()`) and
callers (`metric.py`, `rankers.py`) use their pure NumPy / SciPy implementations.

The library operates only on numeric arrays in memory. Temporary shared-library
extraction for embedded notebooks uses `tempfile.mkdtemp` (in system `/tmp`, never in
`OUT_DIR` / `/kaggle/working`).
"""
from __future__ import annotations

import base64
import ctypes as ct
import lzma
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import norm

_LIB = None
_LIB_PATH = None
_LOAD_ERR = None
_TMP_DIR = None
_TRIED = False

_EXPECTED_VERSION = 1001
_U = ct.c_size_t
_I32 = ct.c_int32
_F64 = ct.c_double
_VP = ct.c_void_p


class _PrepFitArgs(ct.Structure):
    _fields_ = [
        ("n", _U), ("p", _U), ("max_op", _U),
        ("rank_gauss", _I32), ("flags", _I32), ("clip_q", _I32),
        ("x", _VP), ("z_tab", _VP),
        ("med", _VP), ("lo", _VP), ("hi", _VP),
        ("fl", _VP), ("rg_cols", _VP), ("rg_vals", _VP),
        ("mu", _VP), ("sd", _VP), ("info", _VP),
    ]


class _PrepTrArgs(ct.Structure):
    _fields_ = [
        ("n", _U), ("p", _U), ("out_p", _U), ("n_tr", _U),
        ("clip_q", _I32), ("use_zclip", _I32), ("zclip", _F64), ("n_rg", _U),
        ("x", _VP), ("med", _VP), ("lo", _VP), ("hi", _VP),
        ("fl", _VP), ("rg_cols", _VP), ("rg_vals", _VP),
        ("z_tab", _VP), ("mu", _VP), ("sd", _VP), ("out_z", _VP),
    ]


class _CoxArgs(ct.Structure):
    _fields_ = [
        ("n", _U), ("p", _U),
        ("zo", _VP), ("zt", _VP), ("e_ord", _VP), ("end", _VP),
        ("l2", _F64), ("l1", _F64), ("eps", _F64),
        ("beta", _VP), ("grad", _VP),
    ]


def _as_f64(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a, dtype=np.float64)


def _as_u32(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.uint32)
    return a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a, dtype=np.uint32)


def _disabled() -> bool:
    v = os.environ.get("NBC_DISABLE_NATIVE", "")
    return v.strip().lower() in ("1", "true", "yes", "on")


def _candidate_paths() -> list[Path]:
    out: list[Path] = []
    env_p = os.environ.get("NBC_RUST_LIB", "").strip()
    if env_p:
        out.append(Path(env_p))
    here = globals().get("__file__")
    if here and not str(here).startswith("<"):
        try:
            p = Path(here).resolve()
            out.extend([
                p.parents[2] / "rust" / "novartis_rs" / "target" / "release" / "libnovartis_rs.so",
                p.parents[1] / "rust" / "novartis_rs" / "target" / "release" / "libnovartis_rs.so",
                p.parent / "libnovartis_rs.so",
            ])
        except Exception:
            pass
    return out


def _configure_lib(lib) -> None:
    lib.nb_version.argtypes = []
    lib.nb_version.restype = ct.c_uint32
    lib.nb_set_threads.argtypes = [_U]
    lib.nb_set_threads.restype = None

    lib.nb_harrell_c_batch.argtypes = [_U, _U, _VP, _VP, _VP, _VP]
    lib.nb_harrell_c_batch.restype = _I32

    lib.nb_build_pairs.argtypes = [_U, _VP, _VP, _VP, _VP]
    lib.nb_build_pairs.restype = ct.c_ssize_t

    lib.nb_prep_fit.argtypes = [ct.POINTER(_PrepFitArgs)]
    lib.nb_prep_fit.restype = _I32
    lib.nb_prep_transform.argtypes = [ct.POINTER(_PrepTrArgs)]
    lib.nb_prep_transform.restype = _I32

    lib.nb_cox_loss_grad.argtypes = [ct.POINTER(_CoxArgs)]
    lib.nb_cox_loss_grad.restype = _F64

    lib.nb_linear_pair_obj.argtypes = [_U, _U, _U, _VP, _VP, _VP, _VP, _F64, _VP, _VP]
    lib.nb_linear_pair_obj.restype = _F64

    lib.nb_kernel_pair_obj.argtypes = [_U, _U, _VP, _VP, _VP, _VP, _I32, _F64, _VP, _VP]
    lib.nb_kernel_pair_obj.restype = _F64

    lib.nb_pair_obj_vec.argtypes = [_U, _U, _VP, _VP, _VP, _VP]
    lib.nb_pair_obj_vec.restype = _F64

    lib.nb_pairenet_fit.argtypes = [_U, _U, _U, _VP, _VP, _VP, _VP, _F64, _F64, _U, _F64, _VP]
    lib.nb_pairenet_fit.restype = _I32


def _self_test(lib) -> bool:
    # Quick self-check on invented numbers (no data files touched).
    if int(lib.nb_version()) != _EXPECTED_VERSION:
        return False
    lib.nb_set_threads(1)
    t = np.array([2.0, 2.0, 1.0, 3.0], dtype=np.float64)
    e = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    r = np.array([0.5, 0.2, 0.9, 0.1], dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    rc = lib.nb_harrell_c_batch(4, 1, t.ctypes.data, e.ctypes.data, r.ctypes.data, out.ctypes.data)
    # Permissible pairs: (idx2 t=1 e=1) vs (t=2 c), (t=2 ev), (t=3 c)? e[0]=1,t[0]=2 -> vs t=2 c (idx1)
    # Let's compute brute reference for this exact array instead of hand-counting:
    num = den = 0.0
    for i in range(4):
        for j in range(4):
            if e[i] != 0 and (t[i] < t[j] or (t[i] == t[j] and e[j] == 0)):
                den += 1.0
                if r[i] > r[j]:
                    num += 1.0
                elif r[i] == r[j]:
                    num += 0.5
    if rc != 0 or den == 0 or abs(out[0] - num / den) > 1e-12:
        return False
    return True


def _try_load() -> None:
    global _LIB, _LIB_PATH, _LOAD_ERR, _TMP_DIR, _TRIED
    if _TRIED:
        return
    _TRIED = True
    arch = platform.machine().lower()
    tried: list[str] = []
    candidates: list[bytes | Path] = []
    emb = globals().get("_EMBEDDED_SO_XZ_B64")
    if isinstance(emb, str) and emb.strip():
        if arch in ("x86_64", "amd64"):
            try:
                raw = lzma.decompress(base64.b64decode(emb.encode("ascii")))
                candidates.append(raw)
            except Exception as exc:
                _LOAD_ERR = f"embedded decode failed: {type(exc).__name__}"
        else:
            _LOAD_ERR = f"embedded .so is x86_64, platform is {arch}"
    for p in _candidate_paths():
        candidates.append(p)

    for cand in candidates:
        try:
            if isinstance(cand, Path):
                if not cand.is_file():
                    continue
                lib = ct.CDLL(str(cand))
                _configure_lib(lib)
                if not _self_test(lib):
                    continue
                _LIB = lib
                _LIB_PATH = str(cand)
                return
            else:
                # Bytes of embedded .so: extract into private 0700 temp dir under /tmp.
                tmp = tempfile.mkdtemp(prefix="nbc_rust_so_")
                os.chmod(tmp, 0o700)
                so_path = Path(tmp) / "libnovartis_rs.so"
                fd = os.open(str(so_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(cand)
                except Exception:
                    os.close(fd)
                    raise
                lib = ct.CDLL(str(so_path))
                _configure_lib(lib)
                if not _self_test(lib):
                    continue
                _TMP_DIR = tmp
                _LIB = lib
                _LIB_PATH = str(so_path)
                return
        except Exception as exc:
            tried.append(type(exc).__name__)
            _LOAD_ERR = f"load failed ({type(exc).__name__})"
            continue
    if _LIB is None and _LOAD_ERR is None and tried:
        _LOAD_ERR = "no loadable candidate (" + ",".join(tried[:3]) + ")"


def available() -> bool:
    """True iff Rust FFI is loaded and not disabled via NBC_DISABLE_NATIVE."""
    if _disabled():
        return False
    if _LIB is not None:
        return True
    if not _TRIED:
        _try_load()
    return _LIB is not None


def set_num_threads(n: int) -> None:
    if available():
        _LIB.nb_set_threads(int(max(1, n)))


def backend_info() -> dict:
    return {
        "native_available": available(),
        "lib_path": _LIB_PATH if _LIB is not None else None,
        "load_error": _LOAD_ERR if _LIB is None else None,
        "embedded": bool(globals().get("_EMBEDDED_SO_XZ_B64")),
    }


def harrell_c_many(t, e, risks_2d):
    """Return 1D array of Harrell C for rows of risks_2d (shape models x n), or None."""
    if not available():
        return None
    ts = _as_f64(t)
    es = _as_f64(e)
    rs = _as_f64(risks_2d)
    if rs.ndim != 2 or rs.shape[1] != len(ts):
        return None
    models = int(rs.shape[0])
    if models == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(models, dtype=np.float64)
    rc = _LIB.nb_harrell_c_batch(len(ts), models, ts.ctypes.data, es.ctypes.data, rs.ctypes.data, out.ctypes.data)
    if rc != 0:
        return None
    return out


def build_pairs(t, e):
    """Return (i, j) int64 arrays identical to rankers._pairs order, or None."""
    if not available():
        return None
    ts = _as_f64(t)
    es = _as_f64(e)
    n = len(ts)
    cap = max(1, n * (n - 1) // 2)
    oi = np.empty(cap, dtype=np.uint32)
    oj = np.empty(cap, dtype=np.uint32)
    cnt = _LIB.nb_build_pairs(n, ts.ctypes.data, es.ctypes.data, oi.ctypes.data, oj.ctypes.data)
    if cnt < 0 or cnt > cap:
        return None
    m = int(cnt)
    if m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return oi[:m].astype(np.int64), oj[:m].astype(np.int64)


def prep_fit(x, rank_gauss: bool, flags: bool, clip_q: bool):
    """Fit ScalePrep statistics in Rust and return a packed dict for prep_transform."""
    if not available():
        return None
    xs = _as_f64(x)
    if xs.ndim != 2:
        return None
    n, p = xs.shape
    max_op = max(1, 2 * p)
    # z_tab indexed by integer k = lidx + uidx in 0..=2*n:
    # exact Python formula r = 0.5*(lidx + uidx); u = clip((r + 0.5)/(n+1), 1e-4, 1-1e-4); z = norm.ppf(u)
    kk = np.arange(2 * n + 1, dtype=np.float64)
    rr = 0.5 * kk
    uu = np.clip((rr + 0.5) / (float(n) + 1.0), 1e-4, 1.0 - 1e-4)
    z_tab = np.ascontiguousarray(norm.ppf(uu), dtype=np.float64)

    med = np.empty(p, dtype=np.float64)
    lo = np.empty(p, dtype=np.float64)
    hi = np.empty(p, dtype=np.float64)
    fl = np.empty(p, dtype=np.uint32)
    rg_cols = np.empty(max_op, dtype=np.uint32)
    rg_vals = np.empty(max_op * n, dtype=np.float64)
    mu = np.empty(max_op, dtype=np.float64)
    sd = np.empty(max_op, dtype=np.float64)
    info = np.zeros(3, dtype=np.int64)

    args = _PrepFitArgs(
        n, p, max_op,
        int(bool(rank_gauss)), int(bool(flags)), int(bool(clip_q)),
        xs.ctypes.data, z_tab.ctypes.data,
        med.ctypes.data, lo.ctypes.data, hi.ctypes.data,
        fl.ctypes.data, rg_cols.ctypes.data, rg_vals.ctypes.data,
        mu.ctypes.data, sd.ctypes.data, info.ctypes.data,
    )
    rc = _LIB.nb_prep_fit(ct.byref(args))
    if rc != 0 or int(info[0]) <= 0:
        return None
    out_p, n_fl, n_rg = int(info[0]), int(info[1]), int(info[2])
    return {
        "n_tr": n, "p": p, "out_p": out_p,
        "med": med, "lo": lo, "hi": hi,
        "clip_q": int(bool(clip_q)),
        "fl": fl[:n_fl].copy(), "n_fl": n_fl,
        "rg_cols": rg_cols[:n_rg].copy(), "n_rg": n_rg,
        "rg_vals": np.ascontiguousarray(rg_vals[: n_rg * n], dtype=np.float64),
        "z_tab": z_tab,
        "mu": mu[:out_p].copy(), "sd": sd[:out_p].copy(),
    }


def prep_transform(pack: dict, x, zclip) -> np.ndarray | None:
    """Transform (n_rows, p) feature matrix with packed prep stats via Rust."""
    if not available() or pack is None:
        return None
    xs = _as_f64(x)
    if xs.ndim != 2 or xs.shape[1] != pack["p"]:
        return None
    n = int(xs.shape[0])
    if n == 0:
        return np.empty((0, pack["out_p"]), dtype=np.float64)
    out_p = int(pack["out_p"])
    p = int(pack["p"])
    out_z = np.empty((n, out_p), dtype=np.float64)
    use_zc = zclip is not None
    fl_ptr = pack["fl"].ctypes.data if pack["n_fl"] > 0 else None
    n_rg = int(pack["n_rg"])
    args = _PrepTrArgs(
        n, p, out_p, int(pack["n_tr"]),
        int(pack["clip_q"]), int(use_zc), float(zclip) if use_zc else 0.0, n_rg,
        xs.ctypes.data, pack["med"].ctypes.data, pack["lo"].ctypes.data, pack["hi"].ctypes.data,
        fl_ptr,
        pack["rg_cols"].ctypes.data if n_rg > 0 else None,
        pack["rg_vals"].ctypes.data if n_rg > 0 else None,
        pack["z_tab"].ctypes.data if n_rg > 0 else None,
        pack["mu"].ctypes.data, pack["sd"].ctypes.data, out_z.ctypes.data,
    )
    rc = _LIB.nb_prep_transform(ct.byref(args))
    if rc != 0:
        return None
    return out_z


def cox_loss_grad_fn(zo, zt, e_ord, end_u32, l2: float, l1: float, eps: float = 1e-4):
    """Return closure(beta) -> (loss, grad) running entirely in Rust."""
    if not available():
        return None
    zo_c = _as_f64(zo)
    zt_c = _as_f64(zt)
    eo_c = _as_f64(e_ord)
    end_c = _as_u32(end_u32)
    n, p = zo_c.shape

    def _obj(beta):
        b = _as_f64(beta)
        g = np.empty(p, dtype=np.float64)
        args = _CoxArgs(n, p, zo_c.ctypes.data, zt_c.ctypes.data, eo_c.ctypes.data, end_c.ctypes.data,
                        float(l2), float(l1), float(eps), b.ctypes.data, g.ctypes.data)
        loss = _LIB.nb_cox_loss_grad(ct.byref(args))
        return float(loss), g

    return _obj


def linear_pair_fn(z, zt, ii_u32, jj_u32, l2: float):
    """Return closure(w) -> (loss, grad) for LinearPairM / SplinePairM."""
    if not available():
        return None
    z_c = _as_f64(z)
    zt_c = _as_f64(zt)
    ii_c = _as_u32(ii_u32)
    jj_c = _as_u32(jj_u32)
    n, p = z_c.shape
    m = len(ii_c)

    def _obj(w):
        wc = _as_f64(w)
        g = np.empty(p, dtype=np.float64)
        loss = _LIB.nb_linear_pair_obj(
            n, p, m, z_c.ctypes.data, zt_c.ctypes.data, ii_c.ctypes.data, jj_c.ctypes.data,
            float(l2), wc.ctypes.data, g.ctypes.data,
        )
        return float(loss), g

    return _obj


def kernel_pair_fn(k_mat, ii_u32, jj_u32, wts=None, do_clip: bool = True, l2: float = 0.015):
    """Return closure(a) -> (loss, grad) for PolyPairRG / KernelPairM."""
    if not available():
        return None
    kc = _as_f64(k_mat)
    ii_c = _as_u32(ii_u32)
    jj_c = _as_u32(jj_u32)
    wc = _as_f64(wts) if wts is not None else None
    n = kc.shape[0]
    m = len(ii_c)

    def _obj(a):
        ac = _as_f64(a)
        g = np.empty(n, dtype=np.float64)
        wptr = wc.ctypes.data if wc is not None else None
        loss = _LIB.nb_kernel_pair_obj(
            n, m, kc.ctypes.data, ii_c.ctypes.data, jj_c.ctypes.data,
            wptr, int(bool(do_clip)), float(l2), ac.ctypes.data, g.ctypes.data,
        )
        return float(loss), g

    return _obj


def pair_vec_fn(n: int, ii_u32, jj_u32):
    """Return closure(v_scores) -> (loss, grad_v) matching Codex rankfit pair loss."""
    if not available():
        return None
    ii_c = _as_u32(ii_u32)
    jj_c = _as_u32(jj_u32)
    m = len(ii_c)
    nn = int(n)

    def _obj(v):
        vc = _as_f64(v)
        g = np.empty(nn, dtype=np.float64)
        loss = _LIB.nb_pair_obj_vec(nn, m, vc.ctypes.data, ii_c.ctypes.data, jj_c.ctypes.data, g.ctypes.data)
        return float(loss), g

    return _obj


def pairenet_fit(z, zt, ii_u32, jj_u32, l1: float, l2: float, max_iter: int, step: float):
    """Run FISTA loop for PairElasticNetM entirely in Rust; returns w (len p)."""
    if not available():
        return None
    zc = _as_f64(z)
    ztc = _as_f64(zt)
    ii_c = _as_u32(ii_u32)
    jj_c = _as_u32(jj_u32)
    n, p = zc.shape
    w = np.empty(p, dtype=np.float64)
    rc = _LIB.nb_pairenet_fit(
        n, p, len(ii_c), zc.ctypes.data, ztc.ctypes.data, ii_c.ctypes.data, jj_c.ctypes.data,
        float(l1), float(l2), int(max_iter), float(step), w.ctypes.data,
    )
    if rc != 0:
        return None
    return w
