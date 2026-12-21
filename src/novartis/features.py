"""Landmark Day-99 feature engineering.

Design principles (evidence-based on the competition's public discussions and notebooks):
  1. Strict landmark: longitudinal measurements are restricted to ``day <= 99`` and
     deduplicated per (patient, day) by median, then sorted chronologically by DAY.
  2. Two clinical realities in one test set (and metric!):
       STUDYTYPE == 1 : clinical trial (scheduled visits, protocol-mandated baseline,
                        systematic AE reporting, many patients censored ~first follow-up)
       STUDYTYPE == 2 : routine-care registry (irregular visits, heavy-tailed PFS)
     Because the score is 0.5*C(type 1) + 0.5*C(type 2) (concordance computed SEPARATELY
     inside each STUDYTYPE), we can safely give trial patients predictions from models
     that never touch visit-frequency features, and registry patients predictions from
     registry-optimized models.
  3. Feature groups returned explicitly in ``groups``:
       core      - clean static baseline + prior cancer care + ECOG + QoL + cleaned VS/ECG
                   summaries (NO visit counts, NO post-baseline SAE/CTC flags)
       clinical  - compact subset of core without VS & ECG (purest biology/prior-care block;
                   most robust to schedule shift)
       prior_bio - baseline cancer characteristics + prior treatments/radiation/surgery
                   (super-compact block for ridge Cox / small XGB)
       burden    - smooth aggregate comorbidity/AE distinct counts (no individual rare flags)
       schedule  - long-table visit/record counts (registry-only models)
       sparse    - individual SOC/HLG/ATC binary flags and ETHNIC one-hots (registry-only,
                   tested by ablation rather than trusted blindly)
  4. NEVER used: QRSINTERV and PRINTERV (all-NaN in trials -> guaranteed NaN collapse on
     trial half). PTMEDENDDAY NaN is treated as ongoing/unended at landmark, never as 0.

All columns are created deterministically from fixed lists (no dependence on which
categories happen to appear in test) and strictly numeric float32/float64.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ID

LANDMARK_DAY = 99
LONG_DAY_COLS = {
    "VS": "VSTESTDAY",
    "ECOG": "ECOGDAY",
    "ECG": "ECGDAY",
    "QS1": "QSDAY",
    "QS2": "QSDAY",
}

SPARSE_GROUPS = {
    "SAESOC": (1, 17, None),
    "SAEHLG": (1, 41, {13, 22}),   # 1..41 excluding 13,22 -> exact 40 cols
    "CTCSOC": (1, 17, None),
    "CTCHLG": (1, 25, None),
    "MHSOC": (1, 24, None),
    "MHHLG": (1, 72, None),
    "CMATC": (1, 70, {65}),
}
# Rebuild SAEHLG exact range 1..42 excluding 13 and 22:
SAEHLG_IDX = [i for i in range(1, 43) if i not in (13, 22)]


def _s(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _clean_vs(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out[ID] = df[ID].values
    day = _s(df, "VSTESTDAY")
    out["day"] = day

    h = _s(df, "HEIGHT")
    h_clean = h.where((h >= 120) & (h <= 220))
    w = _s(df, "WEIGHT")
    w_clean = w.where((w >= 25) & (w <= 250))
    hr = _s(df, "HRTRATE")
    hr_clean = hr.where((hr >= 30) & (hr <= 220))
    sbp = _s(df, "SYSBP")
    dbp = _s(df, "DIABP")
    bad_bp = (sbp < 60) | (sbp > 260) | (dbp < 30) | (dbp > 160) | (sbp <= dbp)
    sbp_c = sbp.where(~bad_bp)
    dbp_c = dbp.where(~bad_bp)

    out["hr"] = hr_clean
    out["sbp"] = sbp_c
    out["dbp"] = dbp_c
    out["weight"] = w_clean
    out["height"] = h_clean
    out["pp"] = sbp_c - dbp_c
    out["map"] = dbp_c + (sbp_c - dbp_c) / 3.0
    out["shock"] = hr_clean / sbp_c.replace(0, np.nan)
    return out


def _clean_ecg(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out[ID] = df[ID].values
    out["day"] = _s(df, "ECGDAY")

    # QRSINTERV and PRINTERV intentionally omitted (all NaN in trial half).
    hr = _s(df, "EGHEARTRAT").where(lambda s: (s >= 35) & (s <= 200))
    rr = _s(df, "RRINTERV").where(lambda s: (s >= 300) & (s <= 1800))
    rr_from_hr = 60000.0 / hr.replace(0, np.nan)
    rr_ref = rr.where(rr.notna() & ((rr - rr_from_hr).abs() <= 0.25 * rr), rr_from_hr)

    qt = _s(df, "QTINTERV").where(lambda s: (s >= 250) & (s <= 650))
    qtcf_rep = _s(df, "QTCFTIME")
    qtcf_calc = qt / np.power((rr_ref / 1000.0).clip(lower=0.2), 1.0 / 3.0)
    # Trust reported QTcF when within plausible range and consistent with QT/RR Fridericia.
    qtcf_ok = qtcf_rep.where(
        (qtcf_rep >= 300) & (qtcf_rep <= 580) & ((qtcf_rep - qtcf_calc).abs() <= 40.0),
        qtcf_calc,
    ).clip(300, 600)

    cat = _s(df, "QTINTERCAT")
    out["qtcf"] = qtcf_ok
    out["qt"] = qt
    out["rr"] = rr_ref
    out["hr_ecg"] = hr
    out["qtc_cat"] = cat.where(cat.between(0, 10))
    return out


def _clean_ecog(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out[ID] = df[ID].values
    out["day"] = _s(df, "ECOGDAY")
    ec = _s(df, "ECOG")
    out["ecog"] = ec.where(ec.between(0, 5))
    return out


def _clean_qs(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out[ID] = df[ID].values
    out["day"] = _s(df, "QSDAY")
    if kind == "QS1":
        for c in ("SCORE1", "SCORE2", "SCORE3"):
            out[c.lower()] = _s(df, c).where(lambda s: s.between(0, 100))
    else:
        for c in ("SCORE4", "SCORE5"):
            out[c.lower()] = _s(df, c).where(lambda s: s.between(0, 100))
    return out


def long_summary(
    df: pd.DataFrame,
    cols: list[str],
    prefix: str,
    id_index: pd.Index,
    stats: tuple[str, ...] = (
        "base", "last", "first", "mean", "min", "max", "delta",
        "slope30", "late", "dlate",
    ),
    include_counts: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Vectorized longitudinal summaries over days <= 99.

    base  : measurement closest to baseline (prefers day<=0 closest to 0, then 1..14).
    recent: last measurement with day > 14 (falls back to last overall if none).
    late  : last measurement with day >= 56.
    delta : last - base.  dlate : late - base.
    slope30: OLS slope per 30 days over all valid deduplicated days <= 99 (needs >=2 days).
    """
    n_pat = len(id_index)
    all_out_cols: list[str] = []
    data: dict[str, pd.Series] = {}

    def align(s: pd.Series) -> pd.Series:
        return s.reindex(id_index)

    work = df[[ID, "day"] + [c for c in cols if c in df.columns]].copy()
    work["day"] = pd.to_numeric(work["day"], errors="coerce")
    work = work.dropna(subset=["day"])
    work = work[(work["day"] >= -120) & (work["day"] <= LANDMARK_DAY)]
    # Baseline window should only look at non-negative/post-screening days >= -60 and <=99;
    # 'base' handles early window via priority sort below.

    # Visit counts are computed on raw rows (any measurement recorded, even if one value NaN).
    visit_names: list[str] = []
    if include_counts:
        raw = df[[ID, "day"]].copy()
        raw["day"] = pd.to_numeric(raw["day"], errors="coerce")
        raw = raw.dropna(subset=["day"])
        raw = raw[(raw["day"] >= -60) & (raw["day"] <= LANDMARK_DAY)]
        g = raw.groupby(ID)["day"]
        counts = align(g.size()).fillna(0.0)
        ndays = align(g.nunique()).fillna(0.0)
        n_late = align(raw.loc[raw["day"] >= 56].groupby(ID).size()).fillna(0.0)
        name_n = f"{prefix}n_rows"
        name_d = f"{prefix}n_days"
        name_l = f"{prefix}n_late_days"
        data[name_n] = counts
        data[name_d] = ndays
        data[name_l] = n_late
        visit_names.extend([name_n, name_d, name_l])
        all_out_cols.extend(visit_names)

    if work.empty:
        for c in cols:
            for st in stats:
                nm = f"{prefix}{c}_{st}"
                data[nm] = pd.Series(np.nan, index=id_index, dtype=float)
                all_out_cols.append(nm)
        if "ecog" in cols:
            for nm in (f"{prefix}ecog_ge2", f"{prefix}ecog_worse"):
                data[nm] = pd.Series(0.0, index=id_index, dtype=float)
                all_out_cols.append(nm)
        return pd.DataFrame(data, index=id_index), visit_names

    # Deduplicate (patient, day) by median so multiple records in one day cannot distort order/slope.
    ded = (
        work.groupby([ID, "day"], sort=True)[cols]
        .median()
        .reset_index()
        .sort_values([ID, "day"], kind="mergesort")
    )

    for c in cols:
        d_c = ded[[ID, "day", c]].dropna(subset=[c]).copy()
        vals: dict[str, pd.Series] = {}
        if not d_c.empty:
            g = d_c.groupby(ID)[c]
            first = align(g.first())
            last = align(g.last())
            mean = align(g.mean())
            vmin = align(g.min())
            vmax = align(g.max())

            # Baseline window: day <= 14. Priority: day<=0 closest to 0, else earliest after 0.
            bw = d_c[d_c["day"] <= 14].copy()
            bw["_prio"] = np.where(bw["day"] <= 0, -bw["day"], 10000.0 + bw["day"])
            bw = bw.sort_values([ID, "_prio"], kind="mergesort")
            base = align(bw.groupby(ID)[c].first())

            lw = d_c[d_c["day"] >= 56]
            late = align(lw.groupby(ID)[c].last()) if not lw.empty else pd.Series(np.nan, index=id_index)

            # Slope per 30 days (only patients with >= 2 distinct measurement days for this column).
            d_c["_x"] = d_c["day"].astype(float)
            d_c["_y"] = d_c[c].astype(float)
            d_c["_x2"] = d_c["_x"] ** 2
            d_c["_xy"] = d_c["_x"] * d_c["_y"]
            agg = d_c.groupby(ID)[["_x", "_y", "_x2", "_xy"]].sum()
            agg["_n"] = d_c.groupby(ID)["_x"].size()
            denom = agg["_n"] * agg["_x2"] - agg["_x"] ** 2
            slope_raw = np.where(
                (agg["_n"] >= 2) & (denom > 1e-6),
                30.0 * (agg["_n"] * agg["_xy"] - agg["_x"] * agg["_y"]) / denom.replace(0, np.nan),
                np.nan,
            )
            slope = align(pd.Series(slope_raw, index=agg.index))

            all_map = {
                "base": base, "first": first, "last": last, "mean": mean,
                "min": vmin, "max": vmax, "late": late,
                "delta": last - base, "dlate": late - base, "slope30": slope,
            }
        else:
            empty_s = pd.Series(np.nan, index=id_index, dtype=float)
            all_map = {st: empty_s for st in ("base", "first", "last", "mean", "min", "max", "late", "delta", "dlate", "slope30")}

        for st in stats:
            if st in all_map:
                nm = f"{prefix}{c}_{st}"
                data[nm] = all_map[st].astype(float)
                all_out_cols.append(nm)

    if "ecog" in cols and "ecog" in ded.columns:
        ec = ded.dropna(subset=["ecog"])
        ever2 = align(ec.groupby(ID)["ecog"].max()).ge(2).astype(float).fillna(0.0)
        last_map = all_map.get("last", pd.Series(np.nan, index=id_index))
        base_map = all_map.get("base", pd.Series(np.nan, index=id_index))
        worse = (last_map > base_map).astype(float)
        worse[last_map.isna() | base_map.isna()] = np.nan
        data[f"{prefix}ecog_ge2"] = ever2
        data[f"{prefix}ecog_worse"] = worse
        all_out_cols.extend([f"{prefix}ecog_ge2", f"{prefix}ecog_worse"])

    return pd.DataFrame(data, index=id_index), visit_names


def build_features(
    base: pd.DataFrame,
    tabs: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build all feature groups aligned to ``base`` row order (0..len(base)-1)."""
    ids = base[ID].astype(str).reset_index(drop=True)
    idx = pd.Index(ids.values, name=ID)
    n = len(ids)
    base_p = base.reset_index(drop=True).copy()
    base_p.index = idx
    store: dict[str, np.ndarray] = {}

    groups: dict[str, list[str]] = {
        "core": [],        # clean clinical + prior + cleaned VS/ECOG/QS (some VS/ECG inside core_vs_ecg subgroup)
        "clinical": [],    # subset of core without VS & ECG (pure biology/prior/ECOG/QoL)
        "prior_bio": [],   # super-compact prior cancer + metastases + ECOG + grade/stage (leanest)
        "burden": [],      # aggregate safety/comorbidity burden counts (still excludes individual flags)
        "schedule": [],    # visit / measurement counts on days <= 99 (registry-only)
        "sparse": [],      # individual SAESOC/SAEHLG/CTCSOC/CTCHLG/MHSOC/MHHLG/CMATC flags + ETHNIC
    }
    core_vs_ecg_cols: list[str] = []

    def add(df_part: pd.DataFrame) -> None:
        for c in df_part.columns:
            s = df_part[c]
            if isinstance(s, pd.Series):
                arr = s.to_numpy(dtype=float) if s.index.equals(idx) else s.reindex(idx).to_numpy(dtype=float)
            else:
                arr = np.asarray(s, dtype=np.float64).ravel()
                if len(arr) != n:
                    raise ValueError(f"Feature {c} has length {len(arr)} != n={n}")
            arr = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float32)
            store[c] = arr

    # ------------------------------------------------------------------
    # 1. Baseline demographics, tumor & disease characteristics (table train.csv)
    # ------------------------------------------------------------------
    b = pd.DataFrame(index=idx)

    age = _s(base_p, "AGEGROUP")
    b["b_age"] = age
    b["b_age_young"] = (age <= 2).astype(float).where(age.notna())
    for k in range(1, 9):
        b[f"b_age_cat{k}"] = (age == k).astype(float).where(age.notna())

    meno = _s(base_p, "MENOSTAT")
    b["b_meno"] = meno
    for k in range(1, 5):
        b[f"b_meno_cat{k}"] = (meno == k).astype(float).where(meno.notna())

    s_init = _s(base_p, "STAGEINIT")
    s_bsl = _s(base_p, "STAGEBSL")
    # Sentinels 97/98/99 encode unknown/other in stage columns -> NaN for numeric stage value.
    b["b_stage_init"] = s_init.where(s_init.between(1, 10))
    b["b_stage_bsl"] = s_bsl.where(s_bsl.between(1, 10))
    b["b_stage_diff"] = b["b_stage_bsl"] - b["b_stage_init"]
    b["b_meta"] = _s(base_p, "META").where(lambda s: s.between(0, 5))
    b["b_loc"] = _s(base_p, "LOC").where(lambda s: s.between(1, 20))

    st_day = _s(base_p, "STAGEINITDAY")
    b["b_dx_day"] = st_day.where(st_day.between(-365 * 60, 99))
    b["b_dx_years"] = (-b["b_dx_day"]).clip(lower=0) / 365.25
    b["b_log_dx_years"] = np.log1p(b["b_dx_years"])
    b["b_dx_relapse_2y"] = (b["b_dx_years"] < 2).astype(float).where(b["b_dx_years"].notna())

    grade_raw = _s(base_p, "HISTGRAD")
    grade = grade_raw.where(grade_raw.between(1, 4))
    b["b_grade"] = grade
    b["b_grade_ge3"] = (grade >= 3).astype(float).where(grade.notna())

    # Metastatic sites METALOC1..6 (strong signal: top ablation block in public kernels).
    met_cols = [f"METALOC{i}" for i in range(1, 7)]
    for i in range(1, 7):
        b[f"b_met{i}"] = _s(base_p, f"METALOC{i}")
    met_df = b[[f"b_met{i}" for i in range(1, 7)]]
    b["b_met_sum"] = met_df.sum(axis=1, min_count=1)
    b["b_met_na_n"] = met_df.isna().sum(axis=1).astype(float)

    for i in (1, 2, 3):
        b[f"b_rec{i}"] = _s(base_p, f"RECSTATUS{i}")

    # Index treatment (THERAPY1 fulvestrant/SERD, THERAPY2 NSAI, THERAPY3 steroidal AI, THERAPY4 chemo).
    # THERAPY5 (GnRH) is all-zero in train -> only exposed via extended/sparse group below.
    for i in (1, 2, 3, 4):
        b[f"b_ther{i}"] = _s(base_p, f"THERAPY{i}")
    th_df = b[[f"b_ther{i}" for i in (1, 2, 3, 4)]]
    b["b_ther_sum"] = th_df.sum(axis=1, min_count=1)

    add(b)
    clinical_b_cols = [
        "b_age", "b_age_young", *[f"b_age_cat{k}" for k in range(1, 9)],
        "b_meno", *[f"b_meno_cat{k}" for k in range(1, 5)],
        "b_stage_init", "b_stage_bsl", "b_stage_diff", "b_meta", "b_loc",
        "b_dx_day", "b_dx_years", "b_log_dx_years", "b_dx_relapse_2y",
        "b_grade", "b_grade_ge3",
        *[f"b_met{i}" for i in range(1, 7)], "b_met_sum", "b_met_na_n",
        "b_rec1", "b_rec2", "b_rec3",
        "b_ther1", "b_ther2", "b_ther3", "b_ther4", "b_ther_sum",
    ]
    prior_bio_b_cols = [
        "b_age", "b_meno", "b_stage_init", "b_stage_bsl", "b_meta",
        "b_dx_years", "b_log_dx_years", "b_grade", "b_grade_ge3",
        *[f"b_met{i}" for i in range(1, 7)], "b_met_sum",
        "b_rec1", "b_rec2", "b_rec3", "b_ther1", "b_ther2", "b_ther3", "b_ther4", "b_ther_sum",
    ]
    groups["clinical"].extend(clinical_b_cols)
    groups["prior_bio"].extend(prior_bio_b_cols)

    # ETHNIC one-hot and THERAPY5 only in extended sparse/side group (not core trial models).
    eth = _s(base_p, "ETHNIC")
    eth_df = pd.DataFrame(index=idx)
    for k in range(1, 7):
        eth_df[f"eth_cat{k}"] = (eth == k).astype(float).where(eth.notna())
    add(eth_df)
    groups["sparse"].extend(list(eth_df.columns))

    th5_df = pd.DataFrame({"b_ther5": _s(base_p, "THERAPY5")}, index=idx)
    add(th5_df)
    groups["sparse"].append("b_ther5")

    # ------------------------------------------------------------------
    # 2-3. Prior systemic therapy (PriorMED), radiotherapy (PriorRAD), surgery (PriorSUR)
    # Every column below is created via fixed-name loops with empty-safe aggregations,
    # guaranteeing IDENTICAL column sets even on a 6-row placeholder test.csv.
    # ------------------------------------------------------------------
    def ga(df_sub: pd.DataFrame, col: str, how: str) -> pd.Series:
        """Empty-safe groupby aggregation returning a Series indexed by USUBJID."""
        if df_sub.empty or col not in df_sub.columns:
            return pd.Series(dtype=float)
        grp = df_sub.groupby(ID)[col]
        if how == "size":
            return grp.size().astype(float)
        return getattr(grp, how)()

    # --- PriorMED ---
    pm_raw = tabs.get("PriorMED", pd.DataFrame(columns=[ID]))
    pm_all = pd.DataFrame(index=pm_raw.index)
    pm_all[ID] = pm_raw[ID].astype(str).values
    pm_all["cls"] = _s(pm_raw, "PTMEDNAM")
    pm_all["start"] = _s(pm_raw, "PTMEDSTARTDAY")
    pm_all["end"] = _s(pm_raw, "PTMEDENDDAY")
    pm_all["pset"] = _s(pm_raw, "PTMEDSET")
    pm_all["bresp"] = _s(pm_raw, "PTMEDBRESP")
    pm_all["reas"] = _s(pm_raw, "PTMEDREAS")
    pm_all = pm_all.dropna(subset=["start"])
    pm_all = pm_all[(pm_all["start"] <= LANDMARK_DAY) & (pm_all["start"] >= -365 * 60)].copy()
    pm_all["end_known"] = (
        pm_all["end"].notna() & (pm_all["end"] <= LANDMARK_DAY + 1)
        & (pm_all["end"] >= pm_all["start"] - 1)
    )
    pm_all["end_eff"] = np.where(pm_all["end_known"], pm_all["end"], LANDMARK_DAY)
    pm_all["dur_days"] = (pm_all["end_eff"] - pm_all["start"]).clip(lower=0, upper=365 * 60)
    # Pre-baseline prior courses: started on or before baseline day 0 (clinical prior therapy).
    pm_hist = pm_all[pm_all["start"] <= 0].copy()
    pm_hist["_start_ago"] = -pm_hist["start"]  # days before baseline (smaller = more recent start)

    m_out = pd.DataFrame(index=idx)
    m_cols: list[str] = []
    m_priorbio_cols: list[str] = []

    def m_add(name: str, s: pd.Series, default: float | None = None, in_pb: bool = False) -> None:
        v = s.reindex(idx)
        if default is not None:
            v = v.fillna(default)
        m_out[name] = v.astype(float).values
        m_cols.append(name)
        if in_pb and name not in m_priorbio_cols:
            m_priorbio_cols.append(name)

    has_any_row_tbl = pd.Series(ids.isin(set(pm_raw[ID].astype(str))).astype(float), index=idx)
    m_add("m_has_row_tbl", has_any_row_tbl, 0.0)
    m_add("m_n_course", ga(pm_hist, "dur_days", "size"), 0.0, in_pb=True)
    m_add("m_any", (ga(pm_hist, "dur_days", "size") > 0).astype(float), 0.0, in_pb=True)
    m_add("m_last_start_ago", ga(pm_hist, "_start_ago", "min"), None, in_pb=True)   # min days-ago = latest start
    m_add("m_first_start_ago", ga(pm_hist, "_start_ago", "max"), None, in_pb=True)  # max days-ago = earliest start
    m_add("m_log_last_start_ago", np.log1p(ga(pm_hist, "_start_ago", "min").clip(lower=0)), None)
    m_add("m_log_max_dur_yr", np.log1p(ga(pm_hist, "dur_days", "max") / 365.25), None, in_pb=True)
    m_add("m_log_mean_dur_yr", np.log1p(ga(pm_hist, "dur_days", "mean") / 365.25), None)

    ended_all = pm_hist[pm_hist["end_known"]]
    m_add("m_last_end_day", ga(ended_all, "end", "max"), None, in_pb=True)  # closer to 0 = more recent end
    m_add("m_last_end_ago", (-ga(ended_all, "end", "max")).clip(lower=0), None)
    m_add("m_log_tfi_99", np.log1p((99.0 - ga(ended_all, "end", "max")).clip(lower=0) / 30.0), None, in_pb=True)
    m_add("m_tfi_years", np.log1p((-ga(ended_all, "end", "max")).clip(lower=0) / 365.25), None)

    ongoing_pm = pm_hist[~pm_hist["end_known"]]
    m_add("m_ongoing_any", (ga(ongoing_pm, "dur_days", "size") > 0).astype(float), 0.0, in_pb=True)
    m_add("m_n_ongoing", ga(ongoing_pm, "dur_days", "size"), 0.0)

    # PD response and progression-related discontinuation flags on prior therapies:
    pm_hist["_pd_flag"] = pm_hist["bresp"].eq(4).astype(float)
    pm_hist["_prog_stop"] = pm_hist["reas"].eq(1).astype(float)
    m_add("m_pd_resp", ga(pm_hist, "_pd_flag", "max"), 0.0, in_pb=True)
    m_add("m_prog_stop", ga(pm_hist, "_prog_stop", "max"), 0.0, in_pb=True)
    m_add("m_n_pd_courses", pm_hist.loc[pm_hist["_pd_flag"] == 1].groupby(ID).size().reindex(idx).fillna(0.0) if not pm_hist.empty else pd.Series(0.0, index=idx), 0.0)
    m_add("m_resp_best_min", ga(pm_hist, "bresp", "min"), None)
    m_add("m_resp_mean", ga(pm_hist, "bresp", "mean"), None)

    # Fixed class codes 1..6 (classes 1-4 endocrine, 5-6 chemo-like per public trial-eligibility discussion).
    for c in range(1, 7):
        sub = pm_hist[pm_hist["cls"] == c]
        n_c = ga(sub, "dur_days", "size")
        m_add(f"m_c{c}_n", n_c, 0.0)
        m_add(f"m_c{c}_ever", (n_c > 0).astype(float), 0.0, in_pb=(c in (1, 2, 5)))
        sub_end = sub[sub["end_known"]]
        eg = (-sub_end["end"]).clip(lower=0)
        for tau in (365, 1095):
            kern = (1.0 / (1.0 + eg / tau)).groupby(sub_end[ID]).max() if not sub_end.empty else pd.Series(dtype=float)
            m_add(f"m_c{c}_endk{tau // 365}y", kern, 0.0)
        ong = sub[~sub["end_known"]]
        m_add(f"m_c{c}_ongoing", (ga(ong, "dur_days", "size") > 0).astype(float), 0.0)
        m_add(f"m_c{c}_end_tfi_yr", np.log1p((99.0 - ga(sub_end, "end", "max")).clip(lower=0) / 365.25), None)

    # Endocrine classes 1..4 aggregate
    en = pm_hist[pm_hist["cls"].isin([1, 2, 3, 4])].copy()
    en_end = en[en["end_known"]]
    en_ongo = en[~en["end_known"]]
    en_tfi_days = (99.0 - ga(en_end, "end", "max")).clip(lower=0)
    m_add("m_en_any", (ga(en, "dur_days", "size") > 0).astype(float), 0.0, in_pb=True)
    m_add("m_en_end_tfi_yr", np.log1p(en_tfi_days / 365.25), None, in_pb=True)
    m_add("m_en_tfi_lt1y", (en_tfi_days <= 365).astype(float), 0.0, in_pb=True)
    m_add("m_en_tfi_lt2y", (en_tfi_days <= 730).astype(float), 0.0, in_pb=True)
    m_add("m_en_tfi_gt5y", (en_tfi_days >= 1825).astype(float), 0.0)
    m_add("m_en_ongoing", (ga(en_ongo, "dur_days", "size") > 0).astype(float), 0.0, in_pb=True)
    en["_en_prog"] = (en["reas"].eq(1) | en["bresp"].eq(4)).astype(float)
    m_add("m_en_prog_stop", ga(en, "_en_prog", "max"), 0.0, in_pb=True)

    # Treatment setting 1 = adjuvant, 2 = neoadjuvant, 3 = metastatic/other
    for sc in (1, 2, 3):
        sub_s = pm_hist[pm_hist["pset"] == sc]
        ns = ga(sub_s, "dur_days", "size")
        m_add(f"m_set{sc}_ever", (ns > 0).astype(float), 0.0, in_pb=True)
        m_add(f"m_set{sc}_n", ns, 0.0)
        m_add(f"m_set{sc}_last_start_ago", ga(sub_s, "_start_ago", "min"), None)

    ch = pm_hist[pm_hist["cls"].isin([5, 6])]
    ch3 = ch[ch["pset"] == 3]
    m_add("m_chemo_prior_any", (ga(ch, "dur_days", "size") > 0).astype(float), 0.0, in_pb=True)
    m_add("m_chemo_met_any", (ga(ch3, "dur_days", "size") > 0).astype(float), 0.0)

    add(m_out)
    groups["clinical"].extend([c for c in m_cols if c not in groups["clinical"]])
    groups["prior_bio"].extend([c for c in m_priorbio_cols if c not in groups["prior_bio"]])

    # --- PriorRAD ---
    pr_raw = tabs.get("PriorRAD", pd.DataFrame(columns=[ID]))
    pr = pd.DataFrame(index=pr_raw.index)
    pr[ID] = pr_raw[ID].astype(str).values
    pr["start"] = _s(pr_raw, "RADIOSTARTDAY")
    pr["end"] = _s(pr_raw, "RADIOENDDAY")
    pr["rset"] = _s(pr_raw, "RADIOSET")
    pr["loc"] = _s(pr_raw, "RADIOLOC")
    pr = pr.dropna(subset=["start"])
    pr = pr[(pr["start"] <= 0) & (pr["start"] >= -365 * 60)].copy()
    pr["_s_ago"] = -pr["start"]

    r_out = pd.DataFrame(index=idx)
    r_cols: list[str] = []
    def r_add(name: str, s: pd.Series, default: float | None = None) -> None:
        v = s.reindex(idx)
        if default is not None:
            v = v.fillna(default)
        r_out[name] = v.astype(float).values
        r_cols.append(name)

    r_add("r_any", (ga(pr, "start", "size") > 0).astype(float), 0.0)
    r_add("r_n", ga(pr, "start", "size"), 0.0)
    r_add("r_last_start_ago", ga(pr, "_s_ago", "min"), None)
    r_add("r_first_start_ago", ga(pr, "_s_ago", "max"), None)
    r_add("r_last_end_ago", (-ga(pr, "end", "max")).clip(lower=0), None)
    r_add("r_tfi_yr", np.log1p(r_out["r_last_end_ago"] / 365.25), None)
    pr["_brain"] = pr["loc"].eq(3).astype(float)
    r_add("r_brain", ga(pr, "_brain", "max"), 0.0)
    for lc in range(1, 7):
        pr["_l"] = pr["loc"].eq(lc).astype(float)
        r_add(f"r_loc{lc}", ga(pr, "_l", "max"), 0.0)
    for sc in (1, 2, 3):
        pr["_s"] = pr["rset"].eq(sc).astype(float)
        r_add(f"r_set{sc}", ga(pr, "_s", "max"), 0.0)

    add(r_out)
    groups["clinical"].extend(r_cols)
    groups["prior_bio"].extend([c for c in ("r_any", "r_last_end_ago", "r_tfi_yr", "r_brain") if c in r_cols])

    # --- PriorSUR ---
    ps_raw = tabs.get("PriorSUR", pd.DataFrame(columns=[ID]))
    ps = pd.DataFrame(index=ps_raw.index)
    ps[ID] = ps_raw[ID].astype(str).values
    ps["day"] = _s(ps_raw, "SURGERYDAY")
    ps["resid"] = _s(ps_raw, "SURGERYRESIDIS")
    ps = ps.dropna(subset=["day"])
    ps = ps[(ps["day"] <= 0) & (ps["day"] >= -365 * 60)].copy()
    ps["_ago"] = -ps["day"]

    s_out = pd.DataFrame(index=idx)
    s_cols: list[str] = []
    def s_add(name: str, s: pd.Series, default: float | None = None) -> None:
        v = s.reindex(idx)
        if default is not None:
            v = v.fillna(default)
        s_out[name] = v.astype(float).values
        s_cols.append(name)

    s_add("sur_any", (ga(ps, "day", "size") > 0).astype(float), 0.0)
    s_add("sur_n", ga(ps, "day", "size"), 0.0)
    s_add("sur_last_ago", ga(ps, "_ago", "min"), None)
    s_add("sur_log_last_ago", np.log1p(ga(ps, "_ago", "min")), None)
    s_add("sur_first_ago", ga(ps, "_ago", "max"), None)
    ps["_resid"] = ps["resid"].eq(1).astype(float)
    s_add("sur_resid", ga(ps, "_resid", "max"), 0.0)
    add(s_out)
    groups["clinical"].extend(s_cols)
    groups["prior_bio"].extend([c for c in ("sur_any", "sur_last_ago", "sur_log_last_ago", "sur_resid") if c in s_cols])

    # Disease-history span: earliest record among initial dx, prior med, radiation, surgery.
    pm_pre0 = pm_hist
    pm_min_start = (-pm_pre0.groupby(ID)["start"].min()).reindex(idx) if not pm_pre0.empty else pd.Series(np.nan, index=idx)
    pr_min_start = (-pr.groupby(ID)["start"].min()).reindex(idx) if not pr.empty else pd.Series(np.nan, index=idx)
    ps_min_day = (-ps.groupby(ID)["day"].min()).reindex(idx) if not ps.empty else pd.Series(np.nan, index=idx)
    hist_df = pd.concat([(-b["b_dx_day"]).clip(lower=0), pm_min_start, pr_min_start, ps_min_day], axis=1)
    hist_df.columns = [f"hh{i}" for i in range(hist_df.shape[1])]
    h_out = pd.DataFrame(index=idx)
    h_out["h_earliest_ago_yr"] = hist_df.max(axis=1).clip(lower=0) / 365.25
    h_out["h_log_earliest_yr"] = np.log1p(h_out["h_earliest_ago_yr"])
    add(h_out)
    groups["clinical"].extend(list(h_out.columns))
    groups["prior_bio"].extend(list(h_out.columns))

    # ------------------------------------------------------------------
    # 4. Longitudinal tables: ECOG, QoL, cleaned VS, cleaned ECG (days <= 99)
    # ------------------------------------------------------------------
    all_visit_cols: list[str] = []

    ecog_df, vc = long_summary(
        _clean_ecog(tabs["ECOG"]), ["ecog"], "e_", idx,
        stats=("base", "last", "first", "mean", "min", "max", "delta", "late", "dlate"),
        include_counts=True,
    )
    add(ecog_df.drop(columns=vc, errors="ignore"))
    all_visit_cols.extend(vc)
    ecog_cols = [c for c in ecog_df.columns if c not in vc]
    groups["clinical"].extend(ecog_cols)
    # For lean prior_bio keep baseline ECOG and worsening only (top ablation signal).
    groups["prior_bio"].extend(
        [c for c in ("e_ecog_base", "e_ecog_last", "e_ecog_mean", "e_ecog_delta", "e_ecog_ge2", "e_ecog_worse") if c in ecog_cols]
    )

    q1_df, vc = long_summary(
        _clean_qs(tabs["QS1"], "QS1"), ["score1", "score2", "score3"], "q1_", idx,
        stats=("base", "last", "mean", "delta", "slope30"),
        include_counts=True,
    )
    add(q1_df.drop(columns=vc, errors="ignore"))
    all_visit_cols.extend(vc)
    groups["clinical"].extend([c for c in q1_df.columns if c not in vc])

    q2_df, vc = long_summary(
        _clean_qs(tabs["QS2"], "QS2"), ["score4", "score5"], "q2_", idx,
        stats=("base", "last", "mean", "delta"),
        include_counts=True,
    )
    add(q2_df.drop(columns=vc, errors="ignore"))
    all_visit_cols.extend(vc)
    groups["clinical"].extend([c for c in q2_df.columns if c not in vc])

    # BMI from patient-level median height (robust single height per patient).
    vs_raw = tabs["VS"].copy()
    vs_c = _clean_vs(vs_raw)
    h_med = vs_c.dropna(subset=["height"]).groupby(ID)["height"].median()
    w_tmp = vs_c[[ID, "day", "weight"]].copy()
    w_tmp["h_ref"] = w_tmp[ID].map(h_med)
    w_tmp["bmi"] = w_tmp["weight"] / np.power((w_tmp["h_ref"] / 100.0).clip(lower=1.0), 2)
    w_tmp = w_tmp.dropna(subset=["bmi"])
    w_tmp.loc[(w_tmp["bmi"] < 10) | (w_tmp["bmi"] > 65), "bmi"] = np.nan
    # Combine HR from ECG and VS for a richer heart-rate trajectory (both in core_vs_ecg).
    vs_long = vs_c[[ID, "day", "hr", "sbp", "dbp", "weight", "pp", "map", "shock"]].merge(
        w_tmp[[ID, "day", "bmi"]], on=[ID, "day"], how="left"
    )
    vs_part, vc = long_summary(
        vs_long, ["hr", "sbp", "dbp", "weight", "pp", "map", "shock", "bmi"], "v_", idx,
        stats=("base", "last", "mean", "delta", "min", "max"),
        include_counts=True,
    )
    # Weight % change relative to baseline:
    if "v_weight_base" in vs_part.columns and "v_weight_last" in vs_part.columns:
        vs_part["v_wpct"] = 100.0 * (vs_part["v_weight_last"] - vs_part["v_weight_base"]) / vs_part["v_weight_base"].replace(0, np.nan)
    add(vs_part.drop(columns=vc, errors="ignore"))
    all_visit_cols.extend(vc)
    vs_feat_cols = [c for c in vs_part.columns if c not in vc]
    core_vs_ecg_cols.extend(vs_feat_cols)

    ecg_part, vc = long_summary(
        _clean_ecg(tabs["ECG"]), ["qtcf", "qt", "rr", "hr_ecg", "qtc_cat"], "g_", idx,
        stats=("base", "last", "mean", "delta", "max"),
        include_counts=True,
    )
    # Add cross-source QTcF interval > 450ms and > 480ms burden flags at baseline/any time.
    if "g_qtcf_max" in ecg_part.columns:
        ecg_part["g_qtcf_gt480"] = (ecg_part["g_qtcf_max"] > 480).astype(float).where(ecg_part["g_qtcf_max"].notna())
    add(ecg_part.drop(columns=vc, errors="ignore"))
    all_visit_cols.extend(vc)
    ecg_feat_cols = [c for c in ecg_part.columns if c not in vc]
    core_vs_ecg_cols.extend(ecg_feat_cols)

    # Assemble core = clinical + VS/ECG cleaned summaries (still no schedule counts, no SAE flags).
    groups["core"] = _uniq(list(groups["clinical"]) + list(core_vs_ecg_cols))

    # Schedule-only features: counts of longitudinal rows/days, plus total distinct visit days across
    # VS+ECOG+ECG+QS (pure schedule intensity) and follow-up span of measurements.
    sched = compute_schedule_features(tabs, idx)
    add(sched)
    groups["schedule"] = list(sched.columns)

    # Missingness indicators of baseline laboratory/clinical measurements (registry protocol-driven,
    # so place them in schedule side-group too and never in pure clinical trial views).
    miss_df = pd.DataFrame(index=idx)
    miss_df["m_vs_missing_any"] = sched["s_vs_days"].eq(0).astype(float)
    miss_df["m_ecg_missing_any"] = sched["s_ecg_days"].eq(0).astype(float)
    miss_df["m_qs1_missing_any"] = sched["s_qs1_days"].eq(0).astype(float)
    miss_df["m_ecog_missing_any"] = sched["s_ecog_days"].eq(0).astype(float)
    add(miss_df)
    groups["schedule"].extend(list(miss_df.columns))

    # ------------------------------------------------------------------
    # 5. Burden aggregates (smooth counts) vs quarantined individual sparse flags
    # ------------------------------------------------------------------
    burden = pd.DataFrame(index=idx)
    bur_cols: list[str] = []
    b_base = base_p
    for cnt in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        v = _s(b_base, cnt)
        burden[f"bur_{cnt.lower()}"] = v.values
        burden[f"bur_log_{cnt.lower()}"] = np.log1p(v.clip(lower=0)).values
        bur_cols.extend([f"bur_{cnt.lower()}", f"bur_log_{cnt.lower()}"])
    ae_rib = _s(b_base, "AEACNRIB")
    burden["bur_aeacnrib"] = ae_rib.values
    bur_cols.append("bur_aeacnrib")

    flag_groups_idx = {
        "SAESOC": [f"SAESOC_{i}" for i in range(1, 18)],
        "SAEHLG": [f"SAEHLG_{i}" for i in SAEHLG_IDX],
        "CTCSOC": [f"CTCSOC_{i}" for i in range(1, 18)],
        "CTCHLG": [f"CTCHLG_{i}" for i in range(1, 26)],
        "MHSOC": [f"MHSOC_{i}" for i in range(1, 25)],
        "MHHLG": [f"MHHLG_{i}" for i in range(1, 73)],
        "CMATC": [f"CMATC_{i}" for i in range(1, 71) if i != 65],
    }
    sp_data: dict[str, np.ndarray] = {}
    sp_cols: list[str] = []
    for gname, cols in flag_groups_idx.items():
        vals = np.zeros((len(idx), len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            if c in b_base.columns:
                arr = pd.to_numeric(b_base[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            else:
                arr = np.zeros(len(idx), dtype=np.float32)
            vals[:, j] = arr
        # Binary presence flags (flags >0.5 mean present; absent/NaN -> 0).
        bin_vals = (vals > 0.5).astype(np.float32)
        for j, c in enumerate(cols):
            sp_data[c.lower()] = bin_vals[:, j]
            sp_cols.append(c.lower())
        burden[f"bur_{gname.lower()}_distinct"] = bin_vals.sum(axis=1).astype(float)
        bur_cols.append(f"bur_{gname.lower()}_distinct")

    add(burden)
    add(pd.DataFrame(sp_data, index=idx))
    groups["burden"] = bur_cols
    groups["sparse"] = _uniq(groups["sparse"] + sp_cols)
    groups["schedule"] = _uniq(groups["schedule"])

    # Assemble once at the end (no DataFrame fragmentation, no index misalignment possible).
    out = pd.DataFrame(store, index=idx)
    out.index.name = ID
    arr = out.to_numpy(dtype=np.float64)
    inf_mask = np.isinf(arr)
    if inf_mask.any():
        arr[inf_mask] = np.nan
        out = pd.DataFrame(arr, index=idx, columns=out.columns)
    out = out.reset_index(drop=True)
    out[ID] = ids.values

    # Keep only unique group lists and columns present in `out`.
    present_set = set(out.columns)
    for k in list(groups.keys()):
        groups[k] = [c for c in _uniq(groups[k]) if c in present_set and c != ID]
    return out, groups


def _uniq(items: list[str]) -> list[str]:
    seen: set[str] = set()
    res: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            res.append(it)
    return res


def g_min_align(s: pd.Series, idx: pd.Index, negate: bool = False) -> pd.Series:
    v = s.reindex(idx)
    return -v if negate else v


def compute_schedule_features(tabs: dict[str, pd.DataFrame], idx: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=idx)
    all_days: dict[str, set[float]] = {u: set() for u in idx}
    day_cols = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
    for tname, dcol in day_cols.items():
        t = tabs.get(tname)
        key = tname.lower()
        if t is None or t.empty or dcol not in t.columns:
            out[f"s_{key}_n"] = np.zeros(len(idx))
            out[f"s_{key}_days"] = np.zeros(len(idx))
            continue
        sub = pd.DataFrame({ID: t[ID].astype(str), "day": pd.to_numeric(t[dcol], errors="coerce")})
        sub = sub.dropna(subset=["day"])
        sub = sub[(sub["day"] >= -60) & (sub["day"] <= LANDMARK_DAY)]
        out[f"s_{key}_n"] = sub.groupby(ID).size().reindex(idx).fillna(0).values
        out[f"s_{key}_days"] = sub.groupby(ID)["day"].nunique().reindex(idx).fillna(0).values
        for uid, d in zip(sub[ID], sub["day"]):
            if uid in all_days:
                all_days[uid].add(round(float(d) / 5.0))  # 5-day buckets -> approximate distinct visit occasions

    occ = pd.Series({u: len(v) for u, v in all_days.items()}).reindex(idx).fillna(0).astype(float)
    out["s_total_occasions"] = occ.values
    out["s_log_total_n"] = np.log1p(out["s_vs_n"] + out["s_ecog_n"] + out["s_ecg_n"]).values
    out["s_followup_density"] = (occ / 16.5).clip(0, 3).values
    return out


def select_views(groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Convenient named feature views (models filter further by variance inside each fold)."""
    # clinical = pure biology/prior/ECOG/QoL (no VS, no ECG, no visit counts, no SAE/MH flags)
    # core     = clinical + cleaned VS & cleaned ECG summaries (no visit counts, no SAE flags)
    # prior_bio= leanest biology/prior-care block
    # reg_full = core + schedule + burden (and sparse only when explicitly requested)
    reg_full = _uniq(list(groups["core"]) + list(groups["schedule"]) + list(groups["burden"]))
    sp_clean = [c for c in groups["sparse"] if c not in groups["clinical"] and c not in groups["core"]]
    return {
        "clinical": list(groups["clinical"]),
        "core": list(groups["core"]),
        "prior_bio": list(groups["prior_bio"]),
        "core_burden": _uniq(list(groups["core"]) + list(groups["burden"])),
        "reg_full": reg_full,
        "reg_sparse": _uniq(reg_full + sp_clean),
    }
