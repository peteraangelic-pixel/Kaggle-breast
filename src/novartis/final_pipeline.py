"""End-to-end dual-domain pipeline (trial-safe vs registry-rich ensembles).

Metric: Score = 0.5 * HarrellC(STUDYTYPE == 1) + 0.5 * HarrellC(STUDYTYPE == 2).
Higher `prediction` = higher risk of earlier progression after Day 99.
"""
from __future__ import annotations

import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import ID, find_data_root, load_split, validate_train_labels
from .metric import harrell_c
from .recipes import fe_compact155, fe_mohsen, fe_v1_plain, select_usable_c3, COMPACT_V3_LIST
from .rankers import (
    CoxBreslowRG, BioProbitRecipe, MohsenV5Recipe, ForkClinicalRecipe, FirstEnsembleRecipe, prank,
)


def make_submission_df(test_ids, raw_scores, sample_sub: pd.DataFrame) -> pd.DataFrame:
    ss_ids = sample_sub[ID].astype(str).values
    ser = pd.Series(np.asarray(raw_scores, dtype=float), index=pd.Series(test_ids).astype(str).values)
    aligned = ser.reindex(ss_ids).to_numpy(dtype=float)
    finite_vals = aligned[np.isfinite(aligned)]
    fill_val = float(np.median(finite_vals)) if finite_vals.size else 0.5
    aligned = np.where(np.isfinite(aligned), aligned, fill_val)
    return pd.DataFrame({ID: ss_ids, "prediction": aligned})


def assert_valid_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame) -> None:
    assert list(sub.columns) == [ID, "prediction"], f"Bad columns {list(sub.columns)}"
    assert len(sub) == len(sample_sub), f"Bad length {len(sub)} vs {len(sample_sub)}"
    assert sub[ID].is_unique, "Duplicate USUBJID in submission"
    assert (sub[ID].values == sample_sub[ID].astype(str).values).all(), "ID order mismatch"
    assert np.isfinite(sub["prediction"].to_numpy(dtype=float)).all(), "Non-finite predictions"


def group_probit(preds: np.ndarray, study_type: np.ndarray) -> np.ndarray:
    st = np.asarray(study_type)
    out = np.zeros(len(preds), dtype=float)
    for s in np.unique(st):
        m = st == s
        out[m] = prank(np.asarray(preds)[m])
    return out


def domain_blend(pred_dict: dict[str, np.ndarray], study_type: np.ndarray,
                 trial_w: dict[str, float], reg_w: dict[str, float]) -> np.ndarray:
    st = np.asarray(study_type)
    out = np.zeros(len(st), dtype=float)
    for s in np.unique(st):
        mask = st == s
        wts = trial_w if s == 1 else reg_w
        acc = np.zeros(int(mask.sum()), dtype=float)
        wsum = 0.0
        for k, w in wts.items():
            if k in pred_dict and np.isfinite(pred_dict[k][mask]).all():
                acc += w * prank(pred_dict[k][mask])
                wsum += w
        if wsum > 0:
            out[mask] = acc / wsum
        else:
            out[mask] = 0.0
    return out


def _fold_plan(T, E, n_splits: int, seeds: tuple[int, ...]) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Return list of (repeat_idx, fold_idx, tr_idx, va_idx) stratified on event x time quartile."""
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=int)
    qs = np.quantile(t, [0.25, 0.5, 0.75])
    strat = e * 4 + np.digitize(t, qs, right=False)
    vals, cnts = np.unique(strat, return_counts=True)
    rare = set(vals[cnts < max(2, n_splits)].tolist())
    strat = np.array([s if s not in rare else 50 + int(ee) for s, ee in zip(strat, e)])
    vals2, cnts2 = np.unique(strat, return_counts=True)
    if (cnts2 < n_splits).any():
        strat = e

    plan = []
    n_splits_eff = max(2, min(int(n_splits), int(len(t))))
    for r, s in enumerate(seeds):
        skf = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=int(s))
        for f, (tr, va) in enumerate(skf.split(np.zeros(len(e)), strat)):
            plan.append((r, f, tr, va))
    return plan


def paired_bootstrap_diff(t, e, pa, pb, n_boot: int = 300, seed: int = 123) -> tuple[float, float, float]:
    t, e = np.asarray(t, float), np.asarray(e, int)
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    rng = np.random.default_rng(seed)
    n = len(t)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ca = harrell_c(t[idx], e[idx], pa[idx])
        cb = harrell_c(t[idx], e[idx], pb[idx])
        if np.isfinite(ca) and np.isfinite(cb):
            diffs.append(cb - ca)
    if not diffs:
        return (0.0, 0.0, 0.0)
    return (float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def fast_cox_v3_baseline(B_tr: pd.DataFrame, B_te: pd.DataFrame, T, E, test_st) -> np.ndarray:
    cols = select_usable_c3(B_tr, min_nonzero=5)
    if not cols:
        cols = list(B_tr.columns[:40])
    Xtr, Xte = B_tr[cols], B_te[cols]
    n_splits = max(2, min(5, len(E) // 4))
    seeds = (2026,)
    bag = np.zeros(len(Xte), dtype=float)
    plan = _fold_plan(T, E, n_splits, seeds)
    kfit = 0
    for _, _, tri, _ in plan:
        m = CoxBreslowRG(l2=2.0, rank_gauss=True, clip_q=True).fit(Xtr.iloc[tri], T[tri], E[tri])
        bag += prank(m.predict(Xte))
        kfit += 1
    return bag / max(kfit, 1)


def run_final_pipeline(
    data_root=None,
    out_dir: str | Path = ".",
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    n_splits: int = 5,
    quick: bool = False,
    run_cv: bool = True,
    save_summary_csv: bool = False,
    trial_weights: dict[str, float] | None = None,
    reg_weights: dict[str, float] | None = None,
) -> dict:
    """Train recipes (5-fold bagging across seeds + full-train refit) and write submission.csv."""
    t_start = _time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = find_data_root(str(data_root) if data_root is not None else None)
    train_b, train_tabs = load_split(root, "train")
    test_b, test_tabs = load_split(root, "test")
    validate_train_labels(train_b)

    sample_path = Path(root) / "sample_submission.csv"
    if sample_path.is_file():
        sample_sub = pd.read_csv(sample_path, dtype={ID: str})
        sample_sub[ID] = sample_sub[ID].astype(str)
    else:
        sample_sub = pd.DataFrame({ID: test_b[ID].astype(str).values, "prediction": 0.5})

    print(f"[data] root={root} | train={train_b.shape} | test={test_b.shape} | "
          f"sample_sub={len(sample_sub)}", flush=True)
    print(f"[data] train STUDYTYPE={train_b['STUDYTYPE'].value_counts().to_dict()} | "
          f"test STUDYTYPE={test_b.get('STUDYTYPE', pd.Series(2, index=test_b.index)).value_counts().to_dict()}", flush=True)

    # Fallback #1: immediately write a valid constant-0.5 submission in `out_dir`.
    sub_const = pd.DataFrame({ID: sample_sub[ID].astype(str).values,
                              "prediction": np.full(len(sample_sub), 0.5, dtype=float)})
    sub_const.to_csv(out_dir / "submission.csv", index=False)

    T = train_b["PROGRESSDAY"].to_numpy(dtype=float)
    E = train_b["PROGRESS"].to_numpy(dtype=int)
    test_st_col = test_b["STUDYTYPE"] if "STUDYTYPE" in test_b.columns else pd.Series(2, index=test_b.index)
    test_st = pd.to_numeric(test_st_col, errors="coerce").fillna(2).to_numpy()

    # Features (all <= day 99 on visit tables)
    tf = _time.perf_counter()
    B_tr = fe_compact155(train_b, train_tabs)
    B_te = fe_compact155(test_b, test_tabs).reindex(columns=B_tr.columns)
    M_tr = fe_mohsen(train_b, train_tabs)
    M_te = fe_mohsen(test_b, test_tabs).reindex(columns=M_tr.columns)
    V_tr = fe_v1_plain(train_b, train_tabs)
    V_te = fe_v1_plain(test_b, test_tabs).reindex(columns=V_tr.columns)
    # Belt-and-suspenders: never feed IDs, targets, or study indicators as predictive features.
    drop_cols = [ID, "PROGRESS", "PROGRESSDAY", "STUDYTYPE"]
    B_tr = B_tr.drop(columns=drop_cols, errors="ignore")
    B_te = B_te.reindex(columns=B_tr.columns)
    M_tr = M_tr.drop(columns=drop_cols, errors="ignore")
    M_te = M_te.reindex(columns=M_tr.columns)
    V_tr = V_tr.drop(columns=drop_cols, errors="ignore")
    V_te = V_te.reindex(columns=V_tr.columns)

    print(f"[features] B(compact bio)={B_tr.shape}, M(mohsen full)={M_tr.shape}, V(v1 plain)={V_tr.shape} "
          f"built in {_time.perf_counter() - tf:.1f}s", flush=True)

    # Fallback #2: 5-fold ridge Cox on usable compact biological columns (wrapped so failure never blocks).
    p_cox_base = np.zeros(len(test_b), dtype=float)
    try:
        p_cox_base = fast_cox_v3_baseline(B_tr, B_te, T, E, test_st)
        sub_base = make_submission_df(test_b[ID], p_cox_base, sample_sub)
        assert_valid_submission(sub_base, sample_sub)
        sub_base.to_csv(out_dir / "submission.csv", index=False)
        print(f"[checkpoint] Ridge-Cox baseline submission written ({_time.perf_counter() - t_start:.1f}s)", flush=True)
    except Exception as exc_b:
        print(f"[checkpoint] WARNING fast Cox baseline failed ({repr(exc_b)[:200]}); constant-0.5 file remains.", flush=True)

    # Recipes to fit: fixed, domain-specific blend weights (never greedy/OOF-fitted).
    trial_weights = trial_weights or {"bio": 0.45, "core3": 0.35, "moh": 0.20}
    reg_weights = reg_weights or {"fork": 0.40, "bio": 0.35, "core3": 0.25}

    recipe_specs = [
        ("bio", B_tr, B_te, lambda: BioProbitRecipe(quick=quick)),
        ("moh", M_tr, M_te, lambda: MohsenV5Recipe(quick=quick)),
        ("core3", V_tr, V_te, lambda: FirstEnsembleRecipe(quick=quick)),
        ("fork", V_tr, V_te, lambda: ForkClinicalRecipe(quick=quick)),
    ]
    needed_keys = {k for k, w in list(trial_weights.items()) + list(reg_weights.items()) if w > 0}
    recipe_specs = [s for s in recipe_specs if s[0] in needed_keys]

    test_blend_parts: dict[str, np.ndarray] = {}
    oof_recipes: dict[str, np.ndarray] = {}
    summary_rows = []

    for key, Vtr_df, Vte_df, factory in recipe_specs:
        t0 = _time.perf_counter()
        # --- 1) Full-train refit (always done) -> p_full ---
        p_full = np.full(len(test_b), np.nan)
        oof_mean_for_key = np.full(len(T), np.nan)
        err_full = None
        try:
            m_full = factory()
            m_full.fit(Vtr_df, T, E)
            p_full = group_probit(m_full.predict(Vte_df), test_st)
        except Exception as exc:
            err_full = repr(exc)
            print(f"[{key}] WARNING full-train fit failed: {err_full[:300]}", flush=True)

        # --- 2) Optional cross-validation + fold bagging ---
        oof_by_rep = []
        bag_test_probit_reps = []
        n_splits_eff = max(2, min(int(n_splits), len(T) // 4))
        seeds_eff = tuple(seeds)
        if run_cv:
            plan = _fold_plan(T, E, n_splits_eff, seeds_eff)
            n_rep = len(seeds_eff)
            oof_mat = np.full((n_rep, len(T)), np.nan)
            bag_mat = np.zeros((n_rep, len(test_b)), dtype=float)
            fold_counts = np.zeros(n_rep, dtype=int)

            # Iterate folds in order (seed grouped in _fold_plan by construction of plan)
            fold_results = []
            for r, f, tri, vai in plan:
                tfold = _time.perf_counter()
                try:
                    m = factory()
                    m.fit(Vtr_df.iloc[tri], T[tri], E[tri])
                    oof_mat[r, vai] = prank(m.predict(Vtr_df.iloc[vai]))
                    if len(test_b) > 0:
                        bag_mat[r] += group_probit(m.predict(Vte_df), test_st)
                    fold_counts[r] += 1
                    dt_f = _time.perf_counter() - tfold
                    fold_results.append(dt_f)
                except Exception as exc_f:
                    print(f"[{key}] WARNING fold fit failed (rep={r}, fold={f}): {repr(exc_f)[:200]}", flush=True)
                if f == n_splits_eff - 1:
                    print(f"[{key}] seed {seeds_eff[r]} fold-bagging finished (rep mean fold time "
                          f"{np.mean(fold_results):.2f}s, elapsed {_time.perf_counter() - t0:.1f}s)", flush=True)

            for r in range(n_rep):
                rep_mask = ~np.isnan(oof_mat[r])
                if rep_mask.sum() > 5:
                    oof_by_rep.append(oof_mat[r])
                if fold_counts[r] > 0:
                    bag_test_probit_reps.append(prank_per_group(bag_mat[r] / fold_counts[r], test_st))

        if oof_by_rep:
            mat_o = np.vstack(oof_by_rep)
            oof_mean_for_key = np.nanmean(mat_o, axis=0)
        elif err_full is None:
            oof_mean_for_key = np.full(len(T), 0.5)

        # --- Combine bagged folds (if CV enabled & non-empty) with full-train fit 50/50 (or 100% fit) ---
        combined_test = np.full(len(test_b), np.nan)
        has_full = bool(np.isfinite(p_full).all())
        for s in np.unique(test_st):
            m_s = test_st == s
            parts = []
            if bag_test_probit_reps:
                bag_avg = np.mean(np.vstack(bag_test_probit_reps), axis=0)
                w_bag = 0.5 if has_full else 1.0
                parts.append((w_bag, prank(bag_avg[m_s])))
            if has_full:
                w_f = 0.5 if bag_test_probit_reps else 1.0
                parts.append((w_f, prank(p_full[m_s])))
            tot_w = sum(w for w, _ in parts)
            combined_test[m_s] = sum(w * v for w, v in parts) / max(tot_w, 1e-12) if tot_w > 0 else 0.5

        if np.isfinite(combined_test).all():
            test_blend_parts[key] = combined_test
        else:
            print(f"[{key}] Dropped from test blend because no finite test predictions.", flush=True)

        if oof_by_rep:
            oof_recipes[key] = oof_mean_for_key
        summary_rows.append({"recipe": key, "seconds": round(_time.perf_counter() - t0, 1),
                             "cv_reps": len(oof_by_rep)})

    # If every recipe somehow failed on test, fall back to the already-saved baseline predictions.
    if not test_blend_parts:
        print("[pipeline] All recipes failed — keeping fast baseline submission.", flush=True)
        sub_fb = make_submission_df(test_b[ID], group_probit(p_cox_base, test_st), sample_sub)
        sub_fb.to_csv(out_dir / "submission.csv", index=False)
        return {"summary_df": pd.DataFrame(summary_rows), "used_fallback": True}

    # Build domain-specific blends over available recipes (renormalised inside `domain_blend`).
    # `domain_blend` ranks predictions strictly WITHIN each STUDYTYPE group, matching the metric 0.5*C1 + 0.5*C2.
    final_st = domain_blend(test_blend_parts, test_st, trial_weights, reg_weights)
    sub_final = make_submission_df(test_b[ID], final_st, sample_sub)
    assert_valid_submission(sub_final, sample_sub)
    sub_final.to_csv(out_dir / "submission.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)

    # Report aggregate OOF metrics on training slices (registry labels only — proxy context, not trial truth)
    if oof_recipes:
        sl = _eval_slices(train_b, train_tabs)
        sl_items = [("c_all", sl["all"]), ("c_pseudo_trial", sl["pseudo_trial"]),
                    ("c_complete_5tabs", sl["complete_5tabs"]), ("c_no_vs_after_63", sl["no_vs_after_63"])]
        rows_eval = []
        all_oofs = dict(oof_recipes)
        # Trial-weight and registry-weight OOF combinations evaluated on registry-label slices:
        tw_oof = np.zeros(len(T), dtype=float)
        rw_oof = np.zeros(len(T), dtype=float)
        for k, w in trial_weights.items():
            if k in oof_recipes:
                tw_oof += w * prank(oof_recipes[k])
        for k, w in reg_weights.items():
            if k in oof_recipes:
                rw_oof += w * prank(oof_recipes[k])
        all_oofs["oof_blend_trialW"] = tw_oof
        all_oofs["oof_blend_regW"] = rw_oof

        print("[cv-oof] Registry-label Harrell C on training slices (trial weights vs registry weights are proxies only):", flush=True)
        for name, pred in all_oofs.items():
            row = {"model": name}
            line = []
            for sname, mask in sl_items:
                m_ok = mask & np.isfinite(pred)
                t_m, e_m = T[m_ok], E[m_ok]
                if m_ok.sum() >= 25 and int(e_m.sum()) >= 8:
                    val = harrell_c(t_m, e_m, pred[m_ok])
                    row[sname] = round(float(val), 5) if np.isfinite(val) else float("nan")
                    line.append(f"{sname}={row[sname]:.5f}" if np.isfinite(val) else f"{sname}=nan")
                else:
                    row[sname] = np.nan
            rows_eval.append(row)
            print(f"  {name:20s}: " + ", ".join(line), flush=True)
        summary_df = pd.DataFrame(rows_eval)
        if save_summary_csv:
            summary_df.to_csv(out_dir / "cv_summary.csv", index=False)

    print(f"[done] submission.csv saved in {_time.perf_counter() - t_start:.1f}s total.", flush=True)
    return {
        "oof_recipes": oof_recipes,
        "test_blend_parts": test_blend_parts,
        "summary_df": summary_df,
        "T": T,
        "E": E,
        "train_b": train_b,
        "test_st": test_st,
        "sub_final": sub_final,
        "used_fallback": False,
    }


def prank_per_group(preds: np.ndarray, st: np.ndarray) -> np.ndarray:
    return group_probit(preds, st)


def _eval_slices(base: pd.DataFrame, tabs: dict) -> dict[str, np.ndarray]:
    n = len(base)
    out = {"all": np.ones(n, dtype=bool)}
    ids_str = base[ID].astype(str).values

    # pseudo_trial eligibility proxy (public Naji definition)
    ec = tabs.get("ECOG")
    ecog_b = pd.Series(np.nan, index=ids_str)
    if ec is not None and len(ec) and "ECOG" in ec.columns:
        ecdf = ec.copy()
        ecdf[ID] = ecdf[ID].astype(str)
        ecdf["_d"] = pd.to_numeric(ecdf.get("ECOGDAY", np.nan), errors="coerce")
        ecdf["_v"] = pd.to_numeric(ecdf["ECOG"], errors="coerce")
        ecdf = ecdf.dropna(subset=["_d", "_v"])
        ecdf = ecdf[ecdf["_d"] <= 99]
        if len(ecdf):
            ecdf = ecdf[ecdf["_d"] <= 14]
            ecdf["_p"] = np.where(ecdf["_d"] <= 0, -ecdf["_d"], 10000.0 + ecdf["_d"])
            ecdf = ecdf.sort_values([ID, "_p"], kind="mergesort")
            ecog_b = ecdf.groupby(ID)["_v"].first().reindex(ids_str)
            ecog_b.index = base.index
    ea = ecog_b.to_numpy(dtype=float)
    age = pd.to_numeric(base.get("AGEGROUP", np.nan), errors="coerce").to_numpy(dtype=float)
    rec1 = pd.to_numeric(base.get("RECSTATUS1", np.nan), errors="coerce").to_numpy(dtype=float)
    meta = pd.to_numeric(base.get("META", np.nan), errors="coerce").to_numpy(dtype=float)
    chemo_ids: set = set()
    pm = tabs.get("PriorMED")
    if pm is not None and len(pm) and {"PTMEDNAM", "PTMEDSET"}.issubset(pm.columns):
        cnam = pd.to_numeric(pm["PTMEDNAM"], errors="coerce")
        cset = pd.to_numeric(pm["PTMEDSET"], errors="coerce")
        chemo_ids = set(pm.loc[cnam.isin([5, 6]) & (cset == 3), ID].astype(str))
    out["pseudo_trial"] = (
        (np.isnan(ea) | (ea <= 1)) & (rec1 != 1) & (meta == 1) & (age <= 4)
        & (~base[ID].astype(str).isin(chemo_ids).to_numpy())
    )

    ok5 = np.ones(n, dtype=bool)
    for tname, dcol in (("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY"), ("QS2", "QSDAY")):
        t = tabs.get(tname)
        sids = set()
        if t is not None and len(t) and dcol in t.columns:
            sids = set(t.loc[pd.to_numeric(t[dcol], errors="coerce") <= 99, ID].astype(str))
        ok5 &= base[ID].astype(str).isin(sids).to_numpy()
    out["complete_5tabs"] = ok5

    vs = tabs.get("VS")
    late_vs = np.zeros(n, dtype=bool)
    if vs is not None and len(vs) and "VSTESTDAY" in vs.columns:
        vd = pd.to_numeric(vs["VSTESTDAY"], errors="coerce")
        vals = sum(pd.to_numeric(vs[c], errors="coerce").notna() for c in ("SYSBP", "DIABP", "HRTRATE") if c in vs.columns)
        mask_l = (vd > 63) & (vd <= 99) & (vals > 0)
        sids_l = set(vs.loc[mask_l, ID].astype(str))
        late_vs = base[ID].astype(str).isin(sids_l).to_numpy()
    out["no_vs_after_63"] = ~late_vs
    return out
