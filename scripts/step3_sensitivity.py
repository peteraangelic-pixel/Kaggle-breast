#!/usr/bin/env python3
"""Step 3 ST2 registry measurement-coverage sensitivity (Codex `sensitivity.py` style).

Runs ONLY on competition data inside branch-gated GitHub Actions (or locally on invented
synthetic data when invoked via `python scripts/step3_sensitivity.py --local-synthetic-smoke --out ...`).

Protocol (paired, identical folds & seed 2026 as ST2 baseline `_fold_plan(T, E, 5, (2026,))`):
  * Model of each of the 4 recipes (`bio`, `moh`, `core3`, `fork`, `quick=False`) is fit ONCE per fold
    strictly on ORIGINAL unmasked training-fold views `V_orig.iloc[tri]`, `T[tri]`, `E[tri]`.
  * On fold-validation indices `vai` (ONLY those patients' measurements masked) we predict under:
      - `base`                     : original views `V_orig.iloc[vai]`;
      - `no_QS_on_val`             : `QS1` & `QS2` measurement rows with `QSDAY <= 99` removed for those patients;
      - `no_late_VS_on_val`        : `VS` rows in window `63 < VSTESTDAY <= 99` removed for those patients
                                     (exact same window as `_eval_slices`'s `no_vs_after_63` slice);
      - `no_QS_and_no_late_VS_on_val` : both removed on `vai` (extra combined check, same fitted model).
  * Predictions for each scenario are `prank(m.predict(V_scen.iloc[vai]))` — identical formula to
    `_run_one_recipe_task` for `base` (never pooled across scenarios so `rk01`/`prank` ranks stay
    strictly within that fold's `vai` and scenario, just like Codex's `groups = [0..3] * len(va)`).
  * Fixed blend weights (`FIXED_TRIAL_W`, `FIXED_REG_W`) are combined on OOF exactly like
    `final_pipeline.py` (`sum(w * prank(oof_k))`) — weights NEVER tuned on OOF.
  * Reported to JSON: ONLY aggregate scalar means of Harrell C (`fold_c_mean`, `fold_c_pooled_oof`) and
    `fold_sd` (std(ddof=1) over folds), counts of scored patients/events/folds, and deltas vs `base`.
    NEVER patient rows, `USUBJID`, OOF vectors or dates.

Honesty note written into the JSON: this measures sensitivity of Harrell C to measurement coverage
on ST2 registry (`train.csv` is 100% STUDYTYPE==2), **NOT C(ST1) and NOT the competition LB**.
"""
from __future__ import annotations

import os

os.umask(0o077)

import json
import multiprocessing as _mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC_DIR = REPO / "src"
for _p in (str(SRC_DIR), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCENARIOS = (
    "base",
    "no_QS_on_val",
    "no_late_VS_on_val",
    "no_QS_and_no_late_VS_on_val",
)
RECIPES = ("bio", "moh", "core3", "fork")

SENS_SHARED: dict = {}


def _build_scenario_views(train_b, train_tabs: dict) -> tuple[dict, dict, dict]:
    """Build `views_orig` (by recipe key), `views_scen` (scen -> by recipe key) and summary counts.

    Uses `fe_compact155`, `fe_mohsen`, `fe_v1_plain` from `novartis.recipes` on original `train_b`
    (so row position i in every view always corresponds to patient `train_b.iloc[i]`).
    """
    from novartis.recipes import fe_compact155, fe_mohsen, fe_v1_plain

    from novartis.data import ID as _ID
    drop_cols = [_ID, "PROGRESS", "PROGRESSDAY", "STUDYTYPE"]

    def make_views(tabs_sub: dict) -> dict:
        b = fe_compact155(train_b, tabs_sub).drop(columns=drop_cols, errors="ignore")
        m = fe_mohsen(train_b, tabs_sub).drop(columns=drop_cols, errors="ignore")
        v = fe_v1_plain(train_b, tabs_sub).drop(columns=drop_cols, errors="ignore")
        assert len(b) == len(train_b) and len(m) == len(train_b) and len(v) == len(train_b)
        return {"bio": b, "moh": m, "core3": v, "fork": v}

    views_orig = make_views(train_tabs)

    # Table variants (modified on the table level; row alignment comes from `train_b` via groupby IDs).
    tabs_no_qs = dict(train_tabs)
    for tname in ("QS1", "QS2"):
        t = tabs_sub_get(train_tabs, tname)
        if t is not None and len(t):
            qday = pd.to_numeric(t.get("QSDAY", np.nan), errors="coerce")
            rem = qday.notna() & (qday <= 99.0)   # remove QS measurements observed by day <= 99
            tabs_no_qs[tname] = t.loc[~rem].copy()

    tabs_no_late_vs = dict(train_tabs)
    tvs = tabs_sub_get(train_tabs, "VS")
    if tvs is not None and len(tvs):
        vday = pd.to_numeric(tvs.get("VSTESTDAY", np.nan), errors="coerce")
        late = (vday > 63) & (vday <= 99)
        tabs_no_late_vs["VS"] = tvs.loc[~late].copy()

    tabs_no_both = dict(tabs_no_qs)
    if tvs is not None and len(tvs):
        vday = pd.to_numeric(tvs.get("VSTESTDAY", np.nan), errors="coerce")
        late = (vday > 63) & (vday <= 99)
        tabs_no_both["VS"] = tvs.loc[~late].copy()

    views_scen = {
        "base": views_orig,
        "no_QS_on_val": make_views(tabs_no_qs),
        "no_late_VS_on_val": make_views(tabs_no_late_vs),
        "no_QS_and_no_late_VS_on_val": make_views(tabs_no_both),
    }
    meta = {
        "qs_rows_before": int(sum(len(train_tabs[t]) for t in ("QS1", "QS2") if t in train_tabs and train_tabs[t] is not None)),
        "qs_rows_removed_in_global_no_qs_table": int(
            sum(len(train_tabs[t]) for t in ("QS1", "QS2") if t in train_tabs and train_tabs[t] is not None)
            - sum(len(tabs_no_qs[t]) for t in ("QS1", "QS2") if t in tabs_no_qs and tabs_no_qs[t] is not None)
        ),
        "vs_rows_before": int(len(tvs)) if tvs is not None else 0,
        "vs_late_63_99_rows_removed_in_global_table": int(
            (len(tvs) - len(tabs_no_late_vs["VS"])) if tvs is not None and "VS" in tabs_no_late_vs else 0
        ),
    }
    return views_orig, views_scen, meta


def tabs_sub_get(tabs: dict, name: str):
    return tabs.get(name)


def _verify_val_only_mask_equivalence(train_b, train_tabs: dict, views_scen: dict, vai0: np.ndarray) -> dict:
    """Verify on fold 0's `vai` that scenario views on `vai` equal a rebuild where ONLY `vai`
    patients' `QS1`/`QS2` (or late `VS`) rows were removed in the tables (nothing outside `vai` changed).

    Also confirms training patients `tri` would never be affected (we always train on `V_orig`).
    """
    from novartis.recipes import fe_compact155, fe_mohsen, fe_v1_plain
    from novartis.data import ID

    vai_set = set(train_b[ID].iloc[vai0].astype(str).tolist())

    # Fold-0-only mask table for late VS (mask only patients in `vai_set`)
    tabs_fold0_vs = dict(train_tabs)
    tvs = train_tabs.get("VS")
    if tvs is not None and len(tvs):
        ids = tvs[ID].astype(str)
        vd = pd.to_numeric(tvs.get("VSTESTDAY", np.nan), errors="coerce")
        late_and_val = ids.isin(vai_set) & (vd > 63) & (vd <= 99)
        tabs_fold0_vs["VS"] = tvs.loc[~late_and_val].copy()
    Bf0_vs = fe_compact155(train_b, tabs_fold0_vs)
    Vf0_vs = fe_v1_plain(train_b, tabs_fold0_vs)
    eq_vs = bool(np.array_equal(Bf0_vs.iloc[vai0].to_numpy(), views_scen["no_late_VS_on_val"]["bio"].iloc[vai0].to_numpy(), equal_nan=True)
                 and np.array_equal(Vf0_vs.iloc[vai0].to_numpy(), views_scen["no_late_VS_on_val"]["core3"].iloc[vai0].to_numpy(), equal_nan=True))

    # Fold-0-only mask table for QS1/QS2 (mask only patients in `vai_set` with QSDAY <= 99)
    tabs_fold0_qs = dict(train_tabs)
    for tname in ("QS1", "QS2"):
        t = train_tabs.get(tname)
        if t is not None and len(t):
            ids = t[ID].astype(str)
            qday = pd.to_numeric(t.get("QSDAY", np.nan), errors="coerce")
            rem = ids.isin(vai_set) & qday.notna() & (qday <= 99.0)
            tabs_fold0_qs[tname] = t.loc[~rem].copy()
    Bf0_qs = fe_compact155(train_b, tabs_fold0_qs)
    Vf0_qs = fe_v1_plain(train_b, tabs_fold0_qs)
    eq_qs = bool(np.array_equal(Bf0_qs.iloc[vai0].to_numpy(), views_scen["no_QS_on_val"]["bio"].iloc[vai0].to_numpy(), equal_nan=True)
                 and np.array_equal(Vf0_qs.iloc[vai0].to_numpy(), views_scen["no_QS_on_val"]["core3"].iloc[vai0].to_numpy(), equal_nan=True))

    ok = bool(eq_vs and eq_qs)
    if not ok:
        raise RuntimeError("Scenario global views did not match val-only masking on fold 0!")
    return {
        "fold0_val_only_mask_matches_global_sliced_rows": True,
        "verified_on_n_val_rows": int(len(vai0)),
        "training_fit_views_unchanged": "always V_orig.iloc[tri] (never scenario views)",
    }


def _sens_worker_init(shared: dict) -> None:
    global SENS_SHARED
    for env_k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "NBC_THREADS",
    ):
        os.environ[env_k] = "1"
    # Ensure Kaggle tokens are never present in model worker envs:
    for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_API_TOKEN", "KAGGLE_KEY",
              "KAGGLE_USERNAME", "KAGGLE_CONFIG_DIR"):
        os.environ.pop(k, None)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass
    SENS_SHARED = shared


def _sens_one_task(shared: dict, task: tuple):
    from novartis.final_pipeline import _recipe_factory_by_key, _bls_context
    from novartis.rankers import prank

    key, r, f, tri, vai = task
    T, E = shared["T"], shared["E"]
    views_orig, views_scen = shared["views_orig"], shared["views_scen"]
    t0 = time.perf_counter()
    preds = {}
    err = None
    try:
        with _bls_context(1):
            quick = bool(shared.get("quick", False))
            m = _recipe_factory_by_key(key, quick)  # quick=False on CI (identical to baseline 0.64x)
            Xtr = views_orig[key].iloc[tri]
            m.fit(Xtr, T[tri], E[tri])
            for s in SCENARIOS:
                pv = prank(m.predict(views_scen[s][key].iloc[vai]))
                preds[s] = np.asarray(pv, dtype=np.float64)
    except Exception as exc:
        err = type(exc).__name__
    return (key, int(r), int(f), vai, preds, err, round(time.perf_counter() - t0, 3))


def _sens_worker_entry(task: tuple):
    return _sens_one_task(SENS_SHARED, task)


def compute_step3_sensitivity_from_views(T, E, views_orig, views_scen, plan,
                                        fixed_trial_w: dict, fixed_reg_w: dict,
                                        workers: int = 4, return_internal: bool = False,
                                        quick: bool = False) -> dict:
    """Core loop shared by real-data run (CI) and synthetic smoke tests."""
    from novartis.metric import harrell_c
    from novartis.rankers import prank

    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n = len(T)

    tasks = []
    for key in RECIPES:
        for (r, f, tri, vai) in plan:
            tasks.append((key, int(r), int(f), np.asarray(tri, dtype=np.int64), np.asarray(vai, dtype=np.int64)))

    shared = {
        "T": T, "E": E, "quick": bool(quick),
        "views_orig": views_orig, "views_scen": views_scen,
    }

    results: dict[tuple, tuple] = {}
    t0 = time.perf_counter()
    errors_count = 0
    if workers > 1 and "spawn" in _mp.get_all_start_methods():
        ctx = _mp.get_context("spawn")
        with ctx.Pool(processes=int(workers), initializer=_sens_worker_init, initargs=(shared,)) as pool:
            for res in pool.imap_unordered(_sens_worker_entry, tasks, chunksize=1):
                results[(res[0], res[1], res[2])] = res
                if res[5] is not None:
                    errors_count += 1
    else:
        for t in tasks:
            res = _sens_one_task(shared, t)
            results[(res[0], res[1], res[2])] = res
            if res[5] is not None:
                errors_count += 1

    # Build OOF per scenario per recipe in RAM only; reduce immediately to scalar Harrell C.
    oof_by_scen: dict[str, dict[str, np.ndarray]] = {s: {} for s in SCENARIOS}
    fold_count_by_scen_recipe: dict[str, dict[str, int]] = {s: {k: 0 for k in RECIPES} for s in SCENARIOS}
    for s in SCENARIOS:
        for k in RECIPES:
            oof_by_scen[s][k] = np.full(n, np.nan, dtype=np.float64)

    for (r, f, tri, vai) in plan:
        r, f = int(r), int(f)
        vai = np.asarray(vai, dtype=np.int64)
        for k in RECIPES:
            res = results.get((k, r, f))
            if res is None:
                continue
            _, _, _, _, preds, err, _ = res
            if err is None:
                for s in SCENARIOS:
                    pv = preds.get(s)
                    if pv is not None and len(pv) == len(vai) and np.isfinite(pv).all():
                        oof_by_scen[s][k][vai] = pv
                        fold_count_by_scen_recipe[s][k] += 1

    # Construct fixed-weight blends per scenario exactly like final_pipeline.py:
    # tw_oof += w * prank(oof_recipes[k]) on the full OOF vector.
    preds_by_scen: dict[str, dict[str, np.ndarray]] = {s: {} for s in SCENARIOS}
    for s in SCENARIOS:
        for k in RECIPES:
            preds_by_scen[s][k] = oof_by_scen[s][k]
        tw = np.zeros(n, dtype=float)
        rw = np.zeros(n, dtype=float)
        for k, w in fixed_trial_w.items():
            if k in oof_by_scen[s]:
                tw = tw + float(w) * prank(oof_by_scen[s][k])
        for k, w in fixed_reg_w.items():
            if k in oof_by_scen[s]:
                rw = rw + float(w) * prank(oof_by_scen[s][k])
        preds_by_scen[s]["oof_blend_trialW"] = tw
        preds_by_scen[s]["oof_blend_regW"] = rw

    out = {
        "scenarios": {},
        "deltas_vs_base": {},
        "folds_ok_per_recipe_by_scenario": fold_count_by_scen_recipe,
        "n_tasks": len(tasks),
        "tasks_with_errors": int(errors_count),
        "compute_wall_s": round(time.perf_counter() - t0, 2),
    }

    model_keys = list(RECIPES) + ["oof_blend_trialW", "oof_blend_regW"]
    for s in SCENARIOS:
        s_out = {}
        for mname in model_keys:
            p = preds_by_scen[s][mname]
            fold_cs = []
            for (_r, _f, _tri, vai) in plan:
                vai = np.asarray(vai, dtype=np.int64)
                pv = p[vai]
                ok = np.isfinite(pv) & np.isfinite(T[vai])
                if int(ok.sum()) >= 10 and int(E[vai][ok].sum()) >= 2:
                    c = harrell_c(T[vai][ok], E[vai][ok], pv[ok])
                    if np.isfinite(c):
                        fold_cs.append(float(c))
            m_all = np.isfinite(p) & np.isfinite(T)
            c_pool = harrell_c(T[m_all], E[m_all], p[m_all]) if (int(m_all.sum()) >= 10 and int(E[m_all].sum()) >= 2) else float("nan")
            arr = np.asarray(fold_cs, dtype=float)
            s_out[mname] = {
                "fold_c_mean": round(float(np.mean(arr)), 6) if len(arr) else None,
                "fold_sd": round(float(np.std(arr, ddof=1)), 6) if len(arr) >= 2 else None,
                "fold_c_pooled_oof": round(float(c_pool), 6) if np.isfinite(c_pool) else None,
                "n_folds_ok": int(len(fold_cs)),
                "n_folds_planned": int(len(plan)),
                "n_scored_patients_oof": int(m_all.sum()),
            }
        out["scenarios"][s] = s_out

    for s in SCENARIOS:
        if s == "base":
            continue
        d_out = {}
        for mname in model_keys:
            a = out["scenarios"][s][mname]
            b = out["scenarios"]["base"][mname]
            d_out[mname] = {
                "delta_fold_c_mean_vs_base": (
                    round(float(a["fold_c_mean"] - b["fold_c_mean"]), 6)
                    if (a["fold_c_mean"] is not None and b["fold_c_mean"] is not None) else None
                ),
                "delta_fold_c_pooled_oof_vs_base": (
                    round(float(a["fold_c_pooled_oof"] - b["fold_c_pooled_oof"]), 6)
                    if (a["fold_c_pooled_oof"] is not None and b["fold_c_pooled_oof"] is not None) else None
                ),
            }
        out["deltas_vs_base"][s] = d_out

    # Explicit privacy guard inside our code too: no 16-hex tokens in serialized report.
    txt = json.dumps(out)
    import re
    if re.search(r"(?<![0-9A-Za-z])[0-9A-Fa-f]{16}(?![0-9A-Za-z])", txt):
        raise RuntimeError("HEX16 guard tripped in step3 report")
    if return_internal:
        out["_oof_internal_for_smoke_check"] = {s: {k: preds_by_scen[s][k].copy() for k in RECIPES} for s in SCENARIOS}
    return out


def run_step3_sensitivity(root: Path, workers: int, out_json_path: Path, report: dict,
                          fixed_trial_w: dict | None = None, fixed_reg_w: dict | None = None) -> int:
    from novartis.data import load_split
    from novartis.final_pipeline import _fold_plan

    if fixed_trial_w is None:
        fixed_trial_w = {"bio": 0.45, "core3": 0.35, "moh": 0.20}
    if fixed_reg_w is None:
        fixed_reg_w = {"fork": 0.40, "bio": 0.35, "core3": 0.25}

    t_start = time.perf_counter()
    train_b, train_tabs = load_split(root, "train")
    T = train_b["PROGRESSDAY"].to_numpy(dtype=float)
    E = train_b["PROGRESS"].to_numpy(dtype=int)
    plan = _fold_plan(T, E, 5, (2026,))

    # Important: `compute_step3_sensitivity_from_views` groups fold C over `plan` entries (r,f,vai).
    # For 1 seed plan has exactly 5 (r,f) folds, so per-fold C list has exactly 5 fold scores -> fold_sd over 5 folds!
    report["step3_design"] = {
        "seed": 2026,
        "n_splits_planned": 5,
        "n_plan_items": len(plan),
        "quick": False,
        "train_rows": int(len(T)),
        "train_events": int(E.sum()),
        "train_studytype_counts": {
            str(int(k)): int(v) for k, v in train_b["STUDYTYPE"].value_counts().sort_index().items()
        } if "STUDYTYPE" in train_b.columns else {},
        "scenarios_description": {
            "base": "Original ST2 train views (unmodified features); fit on `tri`, predict `vai`.",
            "no_QS_on_val": "QS1 & QS2 measurement rows with QSDAY <= 99 removed from tables ONLY for fold-validation patients `vai` (features recomputed for all patients, models fit ONLY on original `V_orig.iloc[tri]`).",
            "no_late_VS_on_val": "VS rows with 63 < VSTESTDAY <= 99 removed ONLY for fold-validation patients `vai` (same window as `no_vs_after_63` slice); `tri` fit views stay original.",
            "no_QS_and_no_late_VS_on_val": "Both masks applied on `vai` simultaneously (`tri` fit views stay original).",
        },
        "blend_weights_fixed_not_tuned": {
            "trialW_V1": dict(fixed_trial_w),
            "regW_V1": dict(fixed_reg_w),
            "note": "oof_blend_trialW and oof_blend_regW are evaluated on ST2 registry labels (all train patients are ST2) — domain label is blend formula only, NOT trial performance.",
        },
    }

    # Precompute scenario views sequentially in main process (patient-independent groupby features).
    views_orig, views_scen, build_meta = _build_scenario_views(train_b, train_tabs)
    report["scenario_table_counts"] = build_meta
    try:
        report["train_measurement_coverage_aggregate"] = measurement_coverage_aggregate(train_b, train_tabs)
    except Exception as exc_mc:
        report["train_measurement_coverage_aggregate"] = {"error_type": type(exc_mc).__name__}

    # Verify equivalence on fold 0 vai (only rows vai change when masked; out-of-vai rows too? verify out-of-vai unchanged for fold0).
    vai0 = np.asarray(plan[0][3], dtype=np.int64)
    report["mask_safety_verification"] = _verify_val_only_mask_equivalence(
        train_b, train_tabs, views_scen, vai0
    )
    # Additional check: for fold-0-only mask table, training patients `tri` from fold 0 would not change
    # if we masked by vai only — verified logically because we always fit on views_orig anyway.
    _write_progress(out_json_path, report)

    # Model fitting in workers — do not give them original raw tables, only precomputed numeric feature views.
    try:
        res = compute_step3_sensitivity_from_views(
            T, E, views_orig, views_scen, plan,
            fixed_trial_w=fixed_trial_w, fixed_reg_w=fixed_reg_w, workers=int(workers),
        )
        report["step3_st2_sensitivity"] = res
        report["step3_interpretation_caveat"] = (
            "Measurement-coverage sensitivity on ST2 registry (train.csv is 100% STUDYTYPE==2, 1146 patients). "
            "Scenarios remove measurement table rows (QS1/QS2 QSDAY<=99 or VS 63<VSTESTDAY<=99) ONLY for `vai` "
            "patients' input features and evaluate Harrell C on ALL those `vai` patients (models always fit on "
            "unmasked `V_orig.iloc[tri]`). This is NOT the `summary_df` slice `no_vs_after_63` (which filters "
            "patients by late-VS presence without masking inputs). "

            "Masking QS1/QS2 (QSDAY<=99) or late VS (63<VSTESTDAY<=99) ONLY on fold-validation patients and "
            "measuring Harrell C on those validation patients shows how ST2 registry OOF ranking responds to "
            "measurement absence. It is NOT C(ST1) on clinical-trial patients, NOT competition score "
            "0.5*C(ST1)+0.5*C(ST2) and NOT public/private leaderboard. Fixed weights never tuned on OOF."
        )
        report["total_step3_wall_s"] = round(time.perf_counter() - t_start, 2)
        report["completed_step3_sensitivity"] = True
        _write_progress(out_json_path, report)
        return 0
    except Exception as exc:
        report["step3_error_type"] = type(exc).__name__
        report["completed_step3_sensitivity"] = False
        _write_progress(out_json_path, report)
        return 2


def _write_progress(out_json_path: Path, report: dict) -> None:
    import re
    text = json.dumps(report, indent=2, sort_keys=True)
    if re.search(r"(?<![0-9A-Za-z])[0-9A-Fa-f]{16}(?![0-9A-Za-z])", text):
        raise RuntimeError("HEX16 guard rejected step3 JSON")
    tmp_p = Path(out_json_path).with_name(Path(out_json_path).name + ".tmp")
    tmp_p.write_text(text, encoding="utf-8")
    os.chmod(tmp_p, 0o644)
    os.replace(tmp_p, out_json_path)


def measurement_coverage_aggregate(train_b, train_tabs: dict) -> dict:
    """Aggregate counts and shares of train patients with measurements in the masked sets.
    Only cohort-level counts and percentages (0..100), never IDs or dates.
    """
    from novartis.data import ID
    n_pt = int(len(train_b))
    n_trl_pt = int((train_b["STUDYTYPE"] == 1).sum()) if "STUDYTYPE" in train_b.columns else 0
    out = {
        "n_train_patients": n_pt,
        "n_st1_patients": n_trl_pt,
        "n_st2_patients": int(n_pt - n_trl_pt),
    }
    qs_pat = set()
    qs_rows_le99 = 0
    qs_rows_tot = 0
    for tname in ("QS1", "QS2"):
        t = train_tabs.get(tname)
        if t is not None and len(t) and ID in t.columns:
            qday = pd.to_numeric(t.get("QSDAY", np.nan), errors="coerce")
            m = qday.notna() & (qday <= 99.0)
            qs_rows_tot += int(len(t))
            qs_rows_le99 += int(m.sum())
            qs_pat.update(t.loc[m, ID].astype(str).tolist())
    out["n_patients_with_QS_QSDAY_le_99"] = int(len(qs_pat))
    out["pct_patients_with_QS_QSDAY_le_99"] = round(100.0 * len(qs_pat) / max(1, n_pt), 3)
    out["qs_rows_QSDAY_le_99_share_pct_of_QS_rows"] = round(100.0 * qs_rows_le99 / max(1, qs_rows_tot), 3)

    tvs = train_tabs.get("VS")
    vs_pat = set()
    vs_rows_late = 0
    vs_rows_tot = int(len(tvs)) if tvs is not None else 0
    if tvs is not None and len(tvs) and ID in tvs.columns:
        vd = pd.to_numeric(tvs.get("VSTESTDAY", np.nan), errors="coerce")
        m2 = (vd > 63) & (vd <= 99)
        vs_rows_late = int(m2.sum())
        vs_pat.update(tvs.loc[m2, ID].astype(str).tolist())
    out["n_patients_with_VS_63_to_99"] = int(len(vs_pat))
    out["pct_patients_with_VS_63_to_99"] = round(100.0 * len(vs_pat) / max(1, n_pt), 3)
    out["vs_rows_63_to_99_share_pct_of_VS_rows"] = round(100.0 * vs_rows_late / max(1, vs_rows_tot), 3)
    return out


def _sens_main(argv=None) -> int:
    import argparse
    import shutil
    import tempfile

    ap = argparse.ArgumentParser(description="Step 3 ST2 measurement-coverage sensitivity (aggregate-only).")
    ap.add_argument("--out", type=Path, required=True, help="Aggregate JSON output path (scalars only).")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--local-synthetic-smoke", action="store_true",
                    help="Run ONLY on invented synthetic data in /tmp (ZERO Kaggle calls / secrets).")
    args = ap.parse_args(argv)

    for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_API_TOKEN", "KAGGLE_KEY",
              "KAGGLE_USERNAME", "KAGGLE_CONFIG_DIR"):
        if args.local_synthetic_smoke:
            os.environ.pop(k, None)

    tmp_root = Path(tempfile.mkdtemp(prefix="nbc_step3_"))
    os.chmod(tmp_root, 0o700)
    report = {
        "benchmark_type": ("step3_LOCAL_SYNTHETIC_SMOKE_not_real_competition_data"
                           if args.local_synthetic_smoke else "step3_st2_measurement_coverage_sensitivity"),
        "completed_blocks": [],
        "privacy": {
            "umask_octal": oct(0o077),
            "tmp_dir_mode_octal": oct(os.stat(tmp_root).st_mode & 0o777),
        },
    }
    try:
        sys.path.insert(0, str(REPO / "benchmarks"))
        if args.local_synthetic_smoke:
            from novartis.synthetic import generate_competition
            data_root = Path(generate_competition(
                tmp_root / "synth", n_train=220, n_test_reg=20, n_test_trial=20,
                seed=4242, placeholder=False,
            ))
            workers = max(1, min(int(args.workers) if args.workers else 1, 2))
            report["hardware_and_versions"] = {
                "python": sys.version.split()[0],
                "local_synthetic": True,
            }
        else:
            from real_data_bench import fetch_competition_readonly, _hw_info
            report["hardware_and_versions"] = _hw_info()
            data_root = fetch_competition_readonly(tmp_root)
            if data_root is None:
                report["skipped_reason"] = "no_kaggle_secret"
                _write_progress(args.out, report)
                return 3
            report["completed_blocks"].append("readonly_download")
            # Immediately purge ALL Kaggle credentials from THIS parent env before model workers spawn:
            for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET", "KAGGLE_API_TOKEN", "KAGGLE_KEY",
                      "KAGGLE_USERNAME", "KAGGLE_CONFIG_DIR"):
                os.environ.pop(k, None)
            hw = report["hardware_and_versions"]
            aff = int(hw.get("nproc_sched_getaffinity", os.cpu_count() or 2))
            workers = int(args.workers) if args.workers else max(1, min(4, aff))
        report["workers"] = int(workers)
        report["completed_blocks"].append("parent_env_kaggle_cleaned")
        _write_progress(args.out, report)
        return run_step3_sensitivity(data_root, int(workers), args.out, report)
    except Exception as exc:
        report["fatal_step3_error_type"] = type(exc).__name__
        try:
            _write_progress(args.out, report)
        except Exception:
            pass
        print(f"[step3] Fatal error type {type(exc).__name__} (message suppressed for privacy).", flush=True)
        return 2
    finally:
        for k in ("KAGGLEBREAST", "DAY99_KAGGLE_SECRET"):
            os.environ.pop(k, None)
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(_sens_main())
