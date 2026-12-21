#!/usr/bin/env python3
"""Real-data benchmarks on Kaggle competition data inside GitHub Actions only.

Privacy & rules guarantees:
  * READ-ONLY Kaggle API (`competitions download` / `kagglehub.competition_download`) for
    Competition Data files. NEVER calls any submission endpoint (`submit`, etc.).
  * `os.umask(0o077)` and private `0700` directories created by `tempfile.mkdtemp` in `/tmp`.
  * Never writes data, patient predictions, OOF vectors, patient IDs or models to repo/git
    or to uploaded artifacts. Everything runs inside a private temp dir removed on exit.
  * Only ONE JSON file (`--out`) is produced for artifact upload, and its contents are
    restricted to: hardware/package info strings, timings (s), speedup ratios, counts
    (rows, folds, workers, model counts), boolean flags and aggregate Harrell C means /
    correlations rounded to 6 decimal places. A final regex check forbids any 16-hex token
    (`USUBJID`) anywhere in the JSON string.
  * Codex `variants` and `predict_final` are run only to produce in-memory arrays that are
    aggregated to fold/summary metrics; `submit_final`, `submit_boost`, `locate` are NEVER
    called or executed (AST filter keeps only `def rank_predict` and `def variants`).

Important scientific honesty note:
  Competition `train.csv` is 100% STUDYTYPE == 2 (registry). Any C-index computed on CV
  folds of `train` is a **ST2 registry proxy** — it is NOT the competition metric
  `0.5*C(ST1) + 0.5*C(ST2)` (trial patients are only in hidden test). Blend weights used
  below are Codex's published constants / our notebook's pre-set constants; they are
  never tuned on OOF results.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import multiprocessing as mp
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

# Keep BLAS single-threaded per process (parallelism comes from `spawn` Pool workers
# or explicit Rayon threads inside our Rust library).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[1]
CODEX_DIR = REPO / "experiments" / "codex_day99"
SRC_DIR = REPO / "src"
for _p in (str(CODEX_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HEX16_RE = re.compile(r"\b[0-9a-f]{16}\b")

# Fixed strings emitted by Codex `actions_compare.fetch` / `classify` that carry no
# credentials or data. Nothing else from the download subprocess is printed.
FETCH_SAFE_LINE_RE = re.compile(
    r"^(Credential mode: (legacy JSON|API token JSON|API token|legacy key)"
    r"|KaggleHub status: [a-z /]{3,40}"
    r"|Download status: [A-Za-z ()/]{3,40}"
    r"|Archive status: [A-Za-z ]{3,30})$"
)


def _hw_info() -> dict:
    try:
        n_aff = int(len(os.sched_getaffinity(0)))
    except Exception:
        n_aff = int(os.cpu_count() or 1)
    model_name = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                model_name = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    import numpy as np
    import scipy
    import sklearn
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "cpu_count": int(os.cpu_count() or 1),
        "nproc_affinity": n_aff,
        "cpu_model_name": model_name,
    }
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except Exception:
        pass
    try:
        import catboost
        info["catboost"] = catboost.__version__
    except Exception:
        pass
    return info


def fetch_competition_readonly(tmp_parent: Path) -> Path | None:
    """Download competition data read-only via Codex's tested `actions_compare.fetch`.

    Returns path to `data/` dir containing train.csv/test.csv, or None if the secret is
    not configured on this runner (e.g. fork PR). Never logs secret or API response text.
    """
    secret = os.environ.get("KAGGLEBREAST", "").strip()
    if not secret:
        print("KAGGLEBREAST secret not present on runner -> real-data benchmark skipped.", flush=True)
        return None

    dl_tmp = tmp_parent / "fetch"
    dl_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)
    child_code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "os.umask(0o077)\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from actions_compare import fetch\n"
        "root = fetch(Path(sys.argv[2]))\n"
        "print('SCHEMA_OK') if (root / 'train.csv').is_file() and (root / 'test.csv').is_file() else None\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR")}
    env["DAY99_KAGGLE_SECRET"] = secret
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(CODEX_DIR), str(dl_tmp)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=600, cwd=str(dl_tmp),
    )
    for line in proc.stdout.splitlines():
        line_s = line.strip()
        if line_s == "SCHEMA_OK":
            continue
        if FETCH_SAFE_LINE_RE.fullmatch(line_s) and not HEX16_RE.search(line_s):
            print(f"[kaggle-readonly] {line_s}", flush=True)
    if proc.returncode != 0 or not (dl_tmp / "data" / "train.csv").is_file():
        print("READ-ONLY Kaggle data download failed (details suppressed to protect credentials).", flush=True)
        raise SystemExit(2)
    return dl_tmp / "data"


# ============================================================================
# Codex model helpers (`predict_final` CHOICE=2 and `variants` from `day99_boost.ipynb`)
# ============================================================================

def _load_codex_modules():
    import model as cx_model
    import candidate as cx_candidate
    import finalists as cx_finalists
    import native_backend as cx_native_backend
    return cx_model, cx_candidate, cx_finalists, cx_native_backend


def _load_variants_fn(cx_finalists, cx_model):
    """Extract ONLY `rank_predict` and `variants` function definitions from cell 9."""
    import nbformat
    from scipy.stats import rankdata

    nb_path = CODEX_DIR / "day99_boost.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)
    src = None
    for c in nb.cells:
        if c.cell_type == "code":
            txt = c.source if isinstance(c.source, str) else "".join(c.source)
            if "def variants(" in txt and "def rank_predict(" in txt:
                src = txt
                break
    assert src is not None, "Could not find `variants` in day99_boost.ipynb"
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("rank_predict", "variants")]
    assert len(keep) == 2, f"Expected 2 function defs, got {len(keep)}"
    ns = {
        "__name__": "codex_day99_boost_variants_only",
        "np": __import__("numpy"),
        "rankdata": rankdata,
        "predict_final": cx_finalists.predict_final,
        "transform": cx_model.transform,
        "Path": Path,
    }
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(nb_path) + "#variants-only", "exec"), ns)
    return ns["variants"]


# Pool context populated explicitly in each `spawn` worker via `initargs` (never fork).
_CX_POOL_CTX: dict = {}


def _cx_pool_init(shared: dict, rankfit_mode: str):
    global _CX_POOL_CTX
    warnings.filterwarnings("ignore")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)

    import numpy as np
    from scipy.optimize import minimize
    cx_model, cx_candidate, cx_finalists, cx_native_backend = _load_codex_modules()
    variants_fn = _load_variants_fn(cx_finalists, cx_model)

    orig_rankfit = cx_finalists.rankfit
    if rankfit_mode != "numpy":
        if rankfit_mode == "codex_rust":
            nb_lib = cx_native_backend.Native()
            # Note: with workers=1 (sequential) we also allow 1 Rayon thread for Codex's pair kernel
            # via its global Rayon pool (RAYON_NUM_THREADS pinned by workflow/initializer env below).
            obj_factory = nb_lib.pair_objective

            def rankfit_impl(x, z, t, e, penalty):
                calculate = obj_factory(t, e)

                def objective(beta):
                    loss, g = calculate(x @ beta)
                    return loss + .5 * penalty * (beta @ beta), x.T @ g + penalty * beta

                res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
                if not res.success:
                    raise RuntimeError("rankfit optimize failed")
                return z @ res.x
        elif rankfit_mode == "our_rust":
            from novartis import native as our_native
            our_native.set_num_threads(int(os.environ.get("NBC_BENCH_RAYON_THREADS", "1")))

            def rankfit_impl(x, z, t, e, penalty):
                pairs = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
                i, j = np.nonzero(pairs)
                if not len(i):
                    return np.zeros(z.shape[0])
                obj_vec = our_native.pair_vec_fn(len(t), i.astype(np.uint32), j.astype(np.uint32))

                def objective(beta):
                    l, g_v = obj_vec(x @ beta)
                    return l + 0.5 * penalty * float(beta @ beta), x.T @ g_v + penalty * beta

                res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
                if not res.success:
                    raise RuntimeError("rankfit optimize failed")
                return z @ res.x
        else:
            raise ValueError(f"Unknown rankfit_mode {rankfit_mode}")
        cx_finalists.rankfit = rankfit_impl
        cx_candidate.rankfit = rankfit_impl
    else:
        cx_finalists.rankfit = orig_rankfit
        cx_candidate.rankfit = orig_rankfit

    _CX_POOL_CTX = {
        "shared": shared, "cx_finalists": cx_finalists, "cx_model": cx_model,
        "variants_fn": variants_fn,
    }


def _eval_one_fold(task: tuple) -> tuple:
    """Pool entry: `(fold_idx, kind, rankfit_mode)` -> `(fold_idx, pred_dict_subset, secs, err)`.

    Runs `predict_final` (`[:, CHOICE=2]`) or `variants` (filtered keys, never any submit).
    Model arrays never leave this call except through in-memory process IPC to the parent
    which aggregates them to OOF C-index immediately and drops them.
    """
    from threadpoolctl import threadpool_limits
    fold_idx, kind, _ = task
    ctx = _CX_POOL_CTX
    shared = ctx["shared"]
    t, e, dom = shared["t"], shared["e"], shared["domains"]
    tr, va = shared["folds"][fold_idx]
    views = shared["views"]

    def slice_panels(p_dict, ix):
        return {k: df.iloc[ix] for k, df in p_dict.items()}

    p_tr = slice_panels(views, tr)
    p_va = slice_panels(views, va)
    t_tr, e_tr, dom_va = t[tr], e[tr], dom[va]

    cx_finalists = ctx["cx_finalists"]
    out_risks: dict = {}
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            with threadpool_limits(limits=1):
                if kind == "predict_final":
                    pf = cx_finalists.predict_final(p_tr, p_va, t_tr, e_tr, dom_va)
                    out_risks["predict_final_CHOICE2"] = pf[:, int(cx_finalists.CHOICE)]
                elif kind == "variants":
                    vd = ctx["variants_fn"](p_tr, p_va, t_tr, e_tr, dom_va)
                    keys = ("v2", "xcox_family", "aft_family", "cat_family", "boost_family", "v2_boost")
                    for k in keys:
                        if k in vd:
                            out_risks[f"variants__{k}"] = vd[k]
                else:
                    raise ValueError(f"Unknown kind {kind}")
        dt = time.perf_counter() - t0
        n_keys_meta = len(vd) if kind == "variants" else 1
        return fold_idx, out_risks, dt, n_keys_meta, None
    except Exception as exc:
        dt = time.perf_counter() - t0
        # Return only exception TYPE name (never arbitrary text with values/IDs).
        return fold_idx, {}, dt, 0, type(exc).__name__


def run_codex_cv_suite(root: Path, workers: int) -> dict:
    """Run fixed 5-fold CV comparisons on Codex models on real data (aggregate only)."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    from sklearn.tree import DecisionTreeRegressor  # noqa: F401 (ensures sklearn tree imports warm)
    from threadpoolctl import threadpool_limits

    cx_model, cx_candidate, cx_finalists, _ = _load_codex_modules()
    base, x, ncore = cx_model.load_features(root, "train")
    views = cx_candidate.panels(base, x, ncore)
    t = base.PROGRESSDAY.to_numpy(dtype=float)
    e = base.PROGRESS.to_numpy(dtype=float)
    dom = base.STUDYTYPE.to_numpy()

    n_st2 = int((dom == 2).sum())
    n_st1 = int((dom == 1).sum())

    # Codex benchmark.py split scheme: StratifiedKFold(5, shuffle=True, random_state=299).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(cx_model.SEED))
    folds = [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
             for tr, va in skf.split(t, e)]

    shared = {"t": t, "e": e, "domains": dom, "views": views, "folds": folds}
    assert n_st1 == 0 and n_st2 == len(t), "Expected train.csv to be 100% STUDYTYPE==2"

    def compute_oof_c(preds_by_fold: list[dict]) -> dict[str, float]:
        """Mean of fold Harrell C (`model.concordance`) averaged equally over 5 folds."""
        keys = set()
        for d in preds_by_fold:
            keys.update(d.keys())
        out = {}
        for k in sorted(keys):
            vals = []
            for f_idx, d in enumerate(preds_by_fold):
                va = folds[f_idx][1]
                if k in d and np.isfinite(d[k]).all() and len(d[k]) == len(va):
                    vals.append(float(cx_model.concordance(t[va], e[va], d[k])))
            if vals:
                out[k] = round(float(np.mean(vals)), 6)
        return out

    report = {
        "data_facts": {
            "train_rows": int(len(t)),
            "train_st2_rows": n_st2,
            "train_st1_rows": n_st1,
            "folds": len(folds),
            "views_panel_keys": sorted(views.keys()),
            "views_total_feature_cols_sum": int(sum(df.shape[1] for df in views.values())),
        },
        "predict_final_ch2": {},
        "variants_v2_boost": {},
        "c77_sweep_c_vs_rust": {},
    }

    def run_suite(kind: str, rankfit_mode: str, mp_workers: int) -> dict:
        t_start = time.perf_counter()
        tasks = [(f, kind, rankfit_mode) for f in range(len(folds))]
        fold_preds: list = [None] * len(folds)
        fit_times = [0.0] * len(folds)
        errs = []
        n_var_keys = 0
        if mp_workers <= 1:
            _cx_pool_init(shared, rankfit_mode)
            for task in tasks:
                fi, pd_d, dt, nkv, err = _eval_one_fold(task)
                fold_preds[fi] = pd_d
                fit_times[fi] = dt
                if err:
                    errs.append({"fold": fi, "err_type": err})
                n_var_keys = max(n_var_keys, int(nkv or 0))
            # Clean up monkeypatch on parent interpreter after sequential run.
            _cx_pool_init_restore(cx_finalists, cx_candidate)
        else:
            env_rayon_prev = os.environ.get("RAYON_NUM_THREADS")
            os.environ["RAYON_NUM_THREADS"] = "1"
            try:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=int(mp_workers), initializer=_cx_pool_init,
                              initargs=(shared, rankfit_mode)) as pool:
                    for fi, pd_d, dt, nkv, err in pool.imap_unordered(_eval_one_fold, tasks, chunksize=1):
                        fold_preds[fi] = pd_d if pd_d is not None else {}
                        fit_times[fi] = dt
                        if err:
                            errs.append({"fold": fi, "err_type": err})
                        n_var_keys = max(n_var_keys, int(nkv or 0))
            finally:
                if env_rayon_prev is None:
                    os.environ.pop("RAYON_NUM_THREADS", None)
                else:
                    os.environ["RAYON_NUM_THREADS"] = env_rayon_prev

        wall = time.perf_counter() - t_start
        assert all(p is not None for p in fold_preds), f"Incomplete fold results for {kind}"
        oof_c = compute_oof_c(fold_preds) if not errs else {}
        return {
            "wall_s": round(wall, 3),
            "fit_only_sum_s": round(sum(fit_times), 3),
            "fold_wall_s": [round(x, 3) for x in fit_times],
            "mp_workers": int(mp_workers),
            "rankfit_mode": rankfit_mode,
            "errors_count": len(errs),
            "errors_types": sorted({d["err_type"] for d in errs}),
            "variants_keys_count": int(n_var_keys),
            "st2_train_oof_c_5fold_mean": oof_c,  # ST2 registry proxy (train is 100% ST2)
        }

    # predict_final CHOICE=2 (NumPy baseline vs native rankfit ablations; seq vs spawn pool)
    pf_seq = run_suite("predict_final", "numpy", 1)
    pf_mp = run_suite("predict_final", "numpy", workers)
    pf_cr = run_suite("predict_final", "codex_rust", workers)
    pf_ours = run_suite("predict_final", "our_rust", workers)
    report["predict_final_ch2"] = {
        "numpy_sequential": pf_seq,
        "numpy_spawn_pool": pf_mp,
        "codex_day99_rust_rankfit_spawn_pool": pf_cr,
        "our_rust_rankfit_spawn_pool": pf_ours,
        "speedup_spawn_pool_vs_sequential": round(pf_seq["wall_s"] / pf_mp["wall_s"], 4) if pf_mp["wall_s"] > 0 else None,
        "speedup_predict_final_codex_rust_rankfit_vs_numpy_same_pool": (
            round(pf_mp["wall_s"] / pf_cr["wall_s"], 4) if pf_cr["wall_s"] > 0 else None
        ),
        "speedup_predict_final_our_rust_rankfit_vs_numpy_same_pool": (
            round(pf_mp["wall_s"] / pf_ours["wall_s"], 4) if pf_ours["wall_s"] > 0 else None
        ),
    }

    # variants / v2_boost (full published 30-key model ensemble; filtered metrics reported)
    var_seq = run_suite("variants", "numpy", 1)
    var_mp = run_suite("variants", "numpy", workers)
    report["variants_v2_boost"] = {
        "numpy_sequential": var_seq,
        "numpy_spawn_pool": var_mp,
        "speedup_spawn_pool_vs_sequential": round(var_seq["wall_s"] / var_mp["wall_s"], 4) if var_mp["wall_s"] > 0 else None,
    }

    # Codex's own 77-config 5-fold sweep: C FFI vs Rust/Rayon (`actions_compare` semantics,
    # run in-process through `rust_search.main` with stdout captured to memory so ONLY
    # aggregate means/timings go into our JSON).
    try:
        import rust_search as rs

        c77_runs = {}
        for label, wpool in (("workers_eq_nproc", min(int(workers), int(os.cpu_count() or workers))),
                             ("workers_2_like_codex_ci", 2)):
            c77_runs[label] = {"workers": int(wpool)}
            for backend in ("c", "rust"):
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    res_df = rs.main(root, backend, int(wpool), 1)
                dt = time.perf_counter() - t0
                c77_runs[label][backend] = {
                    "elapsed_s": round(dt, 3),
                    "folds": int(len(res_df)),
                    "configs_count": int(len(res_df.columns)),
                    "mean_c_top8_names_and_c_6dp": {
                        str(k): round(float(v), 6)
                        for k, v in res_df.mean().nlargest(8).items()
                    },
                    "mean_over_77_configs_c_6dp": round(float(res_df.mean().mean()), 6),
                }
                if backend == "c":
                    df_c = res_df
                else:
                    df_r = res_df
            diff = float(np.max(np.abs(df_c.to_numpy() - df_r.to_numpy())))
            c77_runs[label]["c_vs_rust_speedup"] = round(
                c77_runs[label]["c"]["elapsed_s"] / max(c77_runs[label]["rust"]["elapsed_s"], 1e-6), 4
            )
            c77_runs[label]["max_abs_c_diff_c_vs_rust"] = round(diff, 8)
        report["c77_sweep_c_vs_rust"] = c77_runs
    except Exception as exc:
        report["c77_sweep_c_vs_rust"] = {"error_type": type(exc).__name__}

    return report


def _cx_pool_init_restore(cx_finalists, cx_candidate):
    # Reload clean `rankfit` reference by re-executing candidate.rankfit from module spec:
    import importlib
    m_cand = importlib.reload(cx_candidate)
    cx_finalists.rankfit = m_cand.rankfit
    _CX_POOL_CTX.clear()


def run_our_pipeline_real(root: Path, workers: int) -> dict:
    """Benchmark our own `run_final_pipeline` on real data (fixed BLEND_VARIANT=1 weights).

    Returns aggregate timings and ST2 registry proxy OOF C only. Runs inside private
    `0700` temp output dirs (each removed immediately after reading submission validity).
    Never saves CV summary CSV (`save_summary_csv=False`).
    """
    import numpy as np
    from novartis.final_pipeline import run_final_pipeline
    from novartis.metric import _harrell_c_numpy
    from novartis.rankers import prank

    reg_w = {"fork": 0.40, "bio": 0.35, "core3": 0.25}
    configs = [
        ("numpy_sequential", True, 1, 1),
        ("numpy_spawn_pool", True, workers, 1),
        ("rust_spawn_pool", False, workers, 1),
    ]
    out = {}
    keep_parts = {}
    for name, disable_native, mpw, rayt in configs:
        tmp_o = Path(tempfile.mkdtemp(prefix="nbc_our_out_"))  # 0700 by mkdtemp
        try:
            env_backup = {k: os.environ.get(k) for k in
                          ("NBC_DISABLE_NATIVE", "NBC_THREADS", "NBC_MP_WORKERS")}
            try:
                if disable_native:
                    os.environ["NBC_DISABLE_NATIVE"] = "1"
                else:
                    os.environ.pop("NBC_DISABLE_NATIVE", None)
                os.environ["NBC_THREADS"] = "1"
                os.environ["NBC_MP_WORKERS"] = str(int(mpw))
                buf = io.StringIO()
                buf_err = io.StringIO()
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf_err):
                    res = run_final_pipeline(
                        data_root=str(root),
                        out_dir=tmp_o,
                        seeds=(2026, 2027, 2028),
                        n_splits=5,
                        quick=False,
                        run_cv=True,
                        save_summary_csv=False,
                        mp_workers=int(mpw),
                        rayon_threads=int(rayt),
                    )
                wall = time.perf_counter() - t0
                oof = res.get("oof_recipes") or {}
                T = np.asarray(res.get("T", []), dtype=float)
                E = np.asarray(res.get("E", []), dtype=float)
                c_blend = None
                if oof and len(T) > 0:
                    acc = np.zeros(len(T), dtype=float)
                    wsum = 0.0
                    for k, w in reg_w.items():
                        if k in oof and np.isfinite(oof[k]).all():
                            acc += w * prank(oof[k])
                            wsum += w
                    if wsum > 0:
                        c_blend = float(_harrell_c_numpy(T, E, acc / wsum))
                parts = res.get("test_blend_parts") or {}
                keep_parts[name] = dict(parts) if parts else {}
                sub_csv = tmp_o / "submission.csv"
                files_out = sorted(p.name for p in tmp_o.iterdir() if p.is_file())
                out[name] = {
                    "wall_s": round(wall, 3),
                    "mp_workers": int(mpw),
                    "rayon_threads": int(rayt),
                    "native_disabled": bool(disable_native),
                    "used_fallback": bool(res.get("used_fallback", False)),
                    "recipes_in_oof_count": int(len(oof)),
                    "test_blend_recipe_count": int(len(parts)),
                    "out_dir_only_submission_csv": files_out == ["submission.csv"],
                    "has_submission_csv_file": bool(sub_csv.is_file()),
                    "st2_train_oof_c_regW_proxy": (round(c_blend, 6) if c_blend is not None else None),
                }
            finally:
                for k, v in env_backup.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        finally:
            shutil.rmtree(tmp_o, ignore_errors=True)

    # Aggregate pairwise correlation of full recipe blend parts across runs (scalar only).
    keys_common = sorted(set(keep_parts.get("numpy_spawn_pool", {})) & set(keep_parts.get("rust_spawn_pool", {})))
    corrs = {}
    if keys_common:
        import numpy as np
        for k in keys_common:
            a, b = keep_parts["numpy_spawn_pool"][k], keep_parts["rust_spawn_pool"][k]
            if len(a) == len(b) and len(a) > 1 and np.std(a) > 0 and np.std(b) > 0:
                corrs[f"test_part_pearson_r_{k}"] = round(float(np.corrcoef(a, b)[0, 1]), 6)
    out["numpy_mp_vs_rust_mp_test_part_corrs"] = corrs
    out["speedup_from_spawn_numpy"] = round(
        out["numpy_sequential"]["wall_s"] / max(out["numpy_spawn_pool"]["wall_s"], 1e-6), 4
    )
    out["speedup_from_rust_inside_spawn"] = round(
        out["numpy_spawn_pool"]["wall_s"] / max(out["rust_spawn_pool"]["wall_s"], 1e-6), 4
    )
    out["speedup_combined_vs_numpy_sequential"] = round(
        out["numpy_sequential"]["wall_s"] / max(out["rust_spawn_pool"]["wall_s"], 1e-6), 4
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--skip-our-pipeline", action="store_true")
    args = ap.parse_args()

    os.umask(0o077)
    warnings.filterwarnings("ignore")
    hw = _hw_info()
    workers = int(args.workers) if args.workers else max(1, min(4, hw["nproc_affinity"]))

    tmp_root = Path(tempfile.mkdtemp(prefix="nbc_realbench_"))
    os.chmod(tmp_root, 0o700)
    try:
        data_root = fetch_competition_readonly(tmp_root)
        report = {
            "benchmark_type": "real_data_aggregate_only",
            "rules_note": (
                "Train is 100% STUDYTYPE==2; OOF C on train folds is labeled ST2 registry proxy "
                "(not competition 0.5*C1+0.5*C2). Fixed published weights; no OOF tuning; no Kaggle submit."
            ),
            "privacy": {
                "umask": oct(0o077),
                "temp_dir_mode": oct(os.stat(tmp_root).st_mode & 0o777),
                "temp_dir_outside_repo": str(tmp_root).startswith(tempfile.gettempdir()),
                "no_patient_ids_in_this_json": True,
            },
            "hardware_and_versions": hw,
            "pool_workers_for_spawn": workers,
        }
        if data_root is None:
            report["skipped_real_data"] = True
        else:
            report["codex_models_on_real_data"] = run_codex_cv_suite(data_root, workers)
            if not args.skip_our_pipeline:
                report["our_pipeline_on_real_data"] = run_our_pipeline_real(data_root, workers)

        text = json.dumps(report, indent=2)
        assert not HEX16_RE.search(text), "16-hex token detected in aggregate report!"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        os.chmod(args.out, 0o644)  # aggregate-only file safe for upload-artifact
        print(text, flush=True)
        print(f"[real-bench] wrote aggregate JSON to {args.out}", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
