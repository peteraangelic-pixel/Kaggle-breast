"""Clean-room feature builders matching public LB-verified recipe families.

Three views are built (all strictly from data available at the Day-99 landmark):
1. ``fe_compact155`` -> ``COMPACT_V3_LIST`` (155 compact biological features after
   train-only usability filter). Inspired by caoyupeng's public Apache-2.0 notebook
   "Novartis BC V1 Probit Ensemble" (LB 0.71). Zero visit counts, zero recording
   totals, zero sparse MedDRA/ATC flags, zero QRS/PR intervals.
2. ``fe_v1_plain`` -> ``CORE1`` / ``NOSCHED1`` menus used by kalidenaiarys' public
   Apache-2.0 notebook "Novartis LB 0.71 clinical Cox domain ranks" (LB 0.71).
3. ``fe_mohsen`` -> count-free curated + domain-recency/liver-interaction features
   (``curated_nocount``, ``dom_nocount``, ``noschedcore_dom``) matching Mohsen Alihosseini's
   public "Kaggle_NB" recipe (measured trial C ~0.74 on public probe, CV ~0.64).

All builders return plain float DataFrames with RangeIndex (0..len(base)-1) and a
deterministic set of columns (independent of missing/empty long tables). Every long
measurement is filtered to day <= ``day_max`` (99) explicitly.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

from .data import ID, expected_baseline_columns

SPARSE_PREFIXES = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
TOTALS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
BASE_FEATURE_COLS = list(expected_baseline_columns())
SPARSE_BASE_COLS = [c for c in BASE_FEATURE_COLS if c.startswith(SPARSE_PREFIXES)]


def _s(df: pd.DataFrame, col: str) -> pd.Series:
    """Column as float Series with same index as df (NaN if missing)."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _base_s(base: pd.DataFrame, ids: pd.Index, col: str) -> pd.Series:
    if col not in base.columns:
        return pd.Series(np.nan, index=ids, dtype=float)
    v = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=float)
    return pd.Series(v, index=ids, dtype=float)


def _day_filtered(tabs: dict, name: str, day_col: str, day_max: float = 99.0) -> pd.DataFrame:
    df = tabs.get(name)
    if df is None or len(df) == 0:
        return pd.DataFrame({ID: pd.Series(dtype=object), day_col: pd.Series(dtype=float)})
    df = df.copy()
    if ID not in df.columns:
        return pd.DataFrame({ID: pd.Series(dtype=object), day_col: pd.Series(dtype=float)})
    df[ID] = df[ID].astype(str)
    if day_col in df.columns:
        dv = pd.to_numeric(df[day_col], errors="coerce")
        df = df.loc[dv.notna() & (dv <= day_max)].copy()
        df[day_col] = dv.loc[df.index].astype(float)
    return df



def _endday_series(df: pd.DataFrame, col: str, day_max: float = 99.0) -> pd.Series:
    """Numeric ENDDAY capped at `day_max` (99-day observation window); NaN stays NaN.

    Measured on competition TRAIN in Step 1 (CI `step1-audit`): `PTMEDENDDAY` and
    `RADIOENDDAY` had 0.0% of rows > 99 (and ~97.4% / ~95.7% of non-missing values < 0,
    plus ~1.2% / ~3.6% non-missing shares in 0 < ENDDAY <= 99). This cap is therefore
    a no-op on observed competition train (identical features / OOF) while guarding
    against future end dates beyond day 99. Values in 1..99 and NaN are kept.
    """
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce").astype(float)
    else:
        s = pd.Series(np.nan, index=df.index, dtype=float)
    return s.clip(upper=float(day_max))


def _fill_stat_dict(st: dict, keys, idx: pd.Index, series_map: dict, fill=np.nan) -> None:
    for k in keys:
        if k in series_map and series_map[k] is not None:
            st[k] = pd.Series(series_map[k]).reindex(idx).astype(float)
        else:
            st[k] = pd.Series(np.full(len(idx), fill, dtype=float), index=idx, dtype=float)


def _traj_block(df: pd.DataFrame, day_col: str, vcols: list[str], prefix: str,
                idx: pd.Index, kind: str = "v3") -> dict[str, pd.Series]:
    """Trajectory summaries aligned to idx. Deterministic keys.

    kind='v3'  -> prefix like 'v_' + var + '_' + stat (10 stats incl. _delta, nobs>=2 gate)
    kind='prv' -> prefix like 'v_' + var + '_' + stat (9 stats, no _delta)
    kind='moh' -> prefix like 'VS' + '_' + var + '_' + stat (10 stats) + {prefix}_n, _lastday
    """
    st: dict[str, pd.Series] = {}
    stats_v3 = ("first", "last", "min", "max", "mean", "slope", "delta", "base", "late", "dlate")
    stats_prv = ("first", "last", "min", "max", "mean", "slope", "base", "late", "dlate")
    stats_moh = ("first", "last", "mean", "min", "max", "delta", "base", "late", "dlate", "slope")
    stats = stats_v3 if kind == "v3" else (stats_prv if kind == "prv" else stats_moh)

    if df is not None and len(df) > 0 and day_col in df.columns:
        dff = df.copy()
        dff[day_col] = pd.to_numeric(dff[day_col], errors="coerce")
        dff = dff[dff[day_col].notna()].sort_values([ID, day_col], kind="mergesort")
    else:
        dff = pd.DataFrame({ID: pd.Series(dtype=object), day_col: pd.Series(dtype=float)})

    for v in vcols:
        series = {}
        expected_keys = []
        for sname in stats:
            if kind == "moh":
                ck = f"{prefix}_{v}_{sname}"
            else:
                ck = f"{prefix}{v}_{sname}"
            expected_keys.append(ck)
            series[ck] = None

        if len(dff) > 0 and v in dff.columns:
            vv = pd.to_numeric(dff[v], errors="coerce")
            keep = vv.notna().to_numpy()
            d = pd.DataFrame({ID: dff[ID].to_numpy()[keep], "day": dff[day_col].to_numpy()[keep],
                              "y": vv.to_numpy(dtype=float)[keep]})
            if len(d) > 0:
                g = d.groupby(ID, sort=False)["y"]
                first = g.first()
                last = g.last()
                nobs = g.size()
                smap = {
                    "first": first,
                    "last": last,
                    "min": g.min(),
                    "max": g.max(),
                    "mean": g.mean(),
                }
                if kind in ("v3", "prv"):
                    slope_ser = _ols_slope_per30(d, idx)
                    smap["slope"] = slope_ser
                    if kind == "v3":
                        delta = (last - first).where(nobs >= 2)
                        base, late = _base_late_ser(d)
                        smap.update({"delta": delta, "base": base, "late": late,
                                     "dlate": late - base})
                    else:
                        base, late = _base_late_ser(d)
                        smap.update({"base": base, "late": late, "dlate": late - base})
                else:  # moh: mohsen used g.mean etc. on non-null d and nn from d
                    slope_ser = _ols_slope_per30(d, idx)
                    smap.update({
                        "slope": slope_ser,
                        "delta": last - first,
                    })
                    base, late = _base_late_ser(d)
                    smap.update({"base": base, "late": late, "dlate": late - base})

                for k, val in smap.items():
                    if kind == "moh":
                        ck = f"{prefix}_{v}_{k}"
                    else:
                        ck = f"{prefix}{v}_{k}"
                    series[ck] = val

        _fill_stat_dict(st, expected_keys, idx, series, np.nan)

    if kind == "moh" and len(dff) > 0:
        g_all = dff.groupby(ID)
        st[f"{prefix}_n"] = g_all.size().reindex(idx).fillna(0.0)
        st[f"{prefix}_lastday"] = pd.to_numeric(g_all[day_col].max(), errors="coerce").reindex(idx)
    elif kind == "moh":
        st[f"{prefix}_n"] = pd.Series(0.0, index=idx)
        st[f"{prefix}_lastday"] = pd.Series(np.nan, index=idx)
    return st


def _ols_slope_per30(d: pd.DataFrame, idx: pd.Index) -> pd.Series:
    dd = d.copy()
    dd["x"] = dd["day"].astype(float)
    dd["xx"] = dd["x"] ** 2
    dd["xy"] = dd["x"] * dd["y"]
    S = dd.groupby(ID, sort=False)[["x", "y", "xx", "xy"]].sum()
    nn = dd.groupby(ID, sort=False).size()
    den = nn * S["xx"] - S["x"] ** 2
    slope = ((nn * S["xy"] - S["x"] * S["y"]) / den.where(den > 1e-9)) * 30.0
    return slope.reindex(idx).astype(float)


def _base_late_ser(d: pd.DataFrame):
    # baseline: reading closest to day 0 within day <= 14 (pre-day-0 readings prioritized by distance to 0)
    early = d.loc[d["day"] <= 14].copy()
    early["_k"] = np.where(early["day"].to_numpy() <= 0, -early["day"].to_numpy(),
                           1000.0 + early["day"].to_numpy())
    base = early.sort_values([ID, "_k"], kind="mergesort").groupby(ID, sort=False)["y"].first()
    late = d.loc[d["day"] >= 56].groupby(ID, sort=False)["y"].last()
    return base, late


def _fade_series(days_pos: pd.Series, tau: float) -> pd.Series:
    vals = pd.to_numeric(days_pos, errors="coerce").to_numpy(dtype=float)
    out = np.where(np.isnan(vals), 0.0, 1.0 / (1.0 + np.clip(np.nan_to_num(vals, nan=0.0), 0.0, None) / tau))
    return pd.Series(out, index=days_pos.index, dtype=float)


# =============================================================================
# 1. COMPACT_V3 (caoyupeng-style 155 biological features + extras for domain set)
# =============================================================================
COMPACT_V3_LIST = [
    "p_age", "p_age_young", "p_age_elderly", "p_age_1", "p_age_2", "p_age_3", "p_age_4", "p_age_5",
    "p_meno", "p_age_x_meno", "p_stageinit", "p_st_1_2", "p_st_3", "p_denovo", "p_stagebsl",
    "p_logdx", "p_log_hist_days", "p_recurrent", "p_recurrent_logdx",
    "p_recency_rec_dx_1095", "p_recency_rec_dx_365", "p_rec_short_dfi_5y",
    "p_meta", "p_non_meta", "p_loc",
    "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
    "p_nmeta", "p_liver_or_brain", "p_visceral_cnt", "p_bone_only",
    "p_liver_x_grade", "p_liver_and_multi", "p_liver_non_denovo",
    "p_liver_x_pr_neg", "p_liver_x_young", "p_liver_x_ecog",
    "p_rec1", "p_rec2", "p_rec3", "p_pr_neg", "p_er_or_pr_neg",
    "p_grade", "p_high_grade", "p_grade1", "p_high_grade_x_pr_neg", "p_high_grade_x_pm_rec",
    "p_ther1", "p_ther2", "p_ther3", "p_ae_rib1", "p_ae_rib2",
    "m_n", "m_has", "m_reas_prog", "m_resp_pd", "m_endo_res", "m_endo_primary_res", "m_ongoing",
    "m_recency_start_365", "m_recency_start_730", "m_recency_start_1825",
    "m_recency_end_365", "m_recency_end_1095",
    "m_last_start_over_dx", "m_last_end_over_dx", "m_total_dur",
    "m_log_last_start", "m_log_last_end", "r_log_last_start", "r_log_last_end", "s_log_last",
    "m_cls5_recency", "m_cls2_recency", "m_cls2", "m_set1_recency", "m_set2_recency", "m_set2",
    "m_set3_recency", "m_set3",
    "r_n", "r_recency_start_730", "r_set1_recency", "s_n", "s_recency_730",
    "p_prior_max_recency", "p_prior_mean_recency", "p_prior_any_x_rec",
    "p_fulv_x_pm", "p_fulv_x_pm_rec", "p_liver_x_pm_rec",
    "v_PULSE_PRESSURE_mean", "v_PULSE_PRESSURE_last", "v_PULSE_PRESSURE_max", "v_MEAN_AP_mean", "v_PP_RATIO_mean",
    "v_SHOCK_INDEX_mean", "v_SHOCK_INDEX_max", "v_FUSED_SHOCK_mean", "v_FUSED_SHOCK_last",
    "v_SYSBP_mean", "v_SYSBP_last", "v_DIABP_mean", "v_HRTRATE_mean", "v_FUSED_HR_mean",
    "v_FUSED_HR_max", "v_FUSED_HR_slope", "v_WEIGHT_last", "v_BMI_mean", "v_BSA_mean",
    "v_wpct_last", "v_wpct_late", "v_wloss_ge3", "p_ecog_x_shock", "p_pp_over_age",
    "g_QTCF_R_mean", "g_QTCF_R_last", "g_QTCF_R_delta", "g_QTINTERV_delta",
    "g_RR_R_mean", "g_EGHEARTRAT_delta", "g_qtcf_ge450",
    "e_ECOG_first", "e_ECOG_last", "e_ECOG_mean", "e_ECOG_max", "e_ECOG_slope",
    "e_ECOG_delta", "e_ECOG_dlate", "e_worse", "e_ever_ge1", "e_ever_ge2",
    "q_SCORE1_first", "q_SCORE1_mean", "q_SCORE2_first", "q_SCORE2_mean", "q_SCORE2_last",
    "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_first", "q_SCORE5_mean",
    "q_QS1_NET_first", "q_QS1_NET_mean", "q_QS2_NET_first", "q_QS2_NET_mean",
    "q_GLOBAL_RESERVE_mean", "q_GLOBAL_RESERVE_first", "q_GLOBAL_RESERVE_last",
    "q_GLOBAL_RESERVE_delta", "q_ecog_x_symp", "q_ecog_x_res",
]


def fe_compact155(base: pd.DataFrame, tabs: dict, day_max: float = 99.0) -> pd.DataFrame:
    ids = pd.Index(base[ID].astype(str).values)
    n = len(ids)
    st: dict[str, pd.Series] = {}

    # --- patient block (prefix p_)
    age = _base_s(base, ids, "AGEGROUP")
    meno = _base_s(base, ids, "MENOSTAT")
    st["p_age"] = age
    st["p_age_young"] = (age <= 2).astype(float)
    st["p_age_elderly"] = (age >= 4).astype(float)
    for k in range(1, 6):
        st[f"p_age_{k}"] = (age == k).astype(float)
    st["p_meno"] = meno
    st["p_age_x_meno"] = age * meno
    st["p_eth_cauc"] = (_base_s(base, ids, "ETHNIC") == 1).astype(float)

    stage = _base_s(base, ids, "STAGEINIT")
    dx_days = -_base_s(base, ids, "STAGEINITDAY")  # positive days since initial diagnosis
    st["p_stageinit"] = stage
    st["p_st_1_2"] = stage.between(1, 4).astype(float).where(stage.notna())
    st["p_st_3"] = stage.between(5, 7).astype(float).where(stage.notna())
    st["p_denovo"] = (stage == 8).astype(float).where(stage.notna())
    st["p_stagebsl"] = _base_s(base, ids, "STAGEBSL")
    st["p_dx_days"] = dx_days
    st["p_logdx"] = np.log1p(dx_days.clip(lower=0))

    is_rec = (stage < 8) & stage.notna()
    dx_fill = dx_days.fillna(1e6)
    st["p_recurrent"] = is_rec.astype(float)
    st["p_recurrent_dx_days"] = dx_days.where(is_rec)
    st["p_recurrent_logdx"] = np.log1p(dx_days.where(is_rec).clip(lower=0))
    for tau in (1095, 365):
        st[f"p_recency_rec_dx_{tau}"] = pd.Series(
            np.where(is_rec.to_numpy(), 1.0 / (1.0 + np.clip(np.nan_to_num(dx_days.to_numpy(dtype=float), nan=1e6), 0, None) / tau), 0.0),
            index=ids,
        )
    st["p_rec_short_dfi_5y"] = (is_rec & (dx_days < 1825)).astype(float)
    st["p_rec_short_dfi_2y"] = (is_rec & (dx_days < 730)).astype(float)
    st["p_denovo_dx_delay"] = np.log1p(np.clip(np.where((stage == 8).to_numpy(), dx_days.fillna(0.0).to_numpy(), 0.0), 0, None))

    st["p_meta"] = _base_s(base, ids, "META")
    st["p_non_meta"] = (st["p_meta"] == 0).astype(float)
    st["p_loc"] = _base_s(base, ids, "LOC")
    for k in range(1, 7):
        st[f"p_metaloc{k}"] = _base_s(base, ids, f"METALOC{k}")
    nmeta = pd.concat([st[f"p_metaloc{k}"] for k in range(1, 7)], axis=1).sum(axis=1, min_count=1)
    st["p_nmeta"] = nmeta
    m4 = st["p_metaloc4"]
    m3 = st["p_metaloc3"]
    st["p_liver_or_brain"] = ((m4 == 1) | (m3 == 1)).astype(float)
    visc = pd.concat([st[f"p_metaloc{k}"] for k in (1, 3, 4, 5)], axis=1).sum(axis=1)
    st["p_visceral_cnt"] = visc
    st["p_bone_only"] = ((st["p_metaloc2"] == 1) & (nmeta == 1)).astype(float)
    st["p_liver_and_multi"] = ((m4 == 1) & (nmeta >= 2)).astype(float)
    st["p_liver_non_denovo"] = ((m4 == 1) & is_rec).astype(float)

    for k in range(1, 4):
        st[f"p_rec{k}"] = _base_s(base, ids, f"RECSTATUS{k}")
    pr2 = st["p_rec2"]
    st["p_pr_neg"] = (pr2 == 0).astype(float).where(pr2.notna())
    st["p_er_or_pr_neg"] = ((pr2 == 0) | (st["p_rec3"] == 0)).astype(float)
    grade = _base_s(base, ids, "HISTGRAD")
    grade = grade.where(grade != 99)
    st["p_grade"] = grade
    st["p_high_grade"] = (grade >= 3).astype(float).where(grade.notna())
    st["p_grade1"] = (grade == 1).astype(float).where(grade.notna())

    ae_rib = _base_s(base, ids, "AEACNRIB")
    st["p_ae_rib1"] = (ae_rib == 1).astype(float)
    st["p_ae_rib2"] = (ae_rib == 2).astype(float)
    st["p_ae_rib_any"] = ae_rib.notna().astype(float)
    for k in range(1, 6):
        st[f"p_ther{k}"] = _base_s(base, ids, f"THERAPY{k}")

    # --- longitudinal visits (<=99 only; NO QRS/PR)
    vs_raw = _day_filtered(tabs, "VS", "VSTESTDAY", day_max)
    vs = pd.DataFrame(index=vs_raw.index)
    vs[ID] = vs_raw[ID] if ID in vs_raw else pd.Series(dtype=object)
    if len(vs_raw):
        vs["VSTESTDAY"] = vs_raw["VSTESTDAY"]
        h_med = vs_raw.groupby(ID)["HEIGHT"].median() if "HEIGHT" in vs_raw else pd.Series(dtype=float)
        h_map = vs_raw[ID].map(h_med)
        w = _s(vs_raw, "WEIGHT")
        vs["WEIGHT"] = w
        vs["HEIGHT"] = h_map
        vs["BMI"] = w / (h_map / 100.0) ** 2
        vs["BSA"] = np.sqrt(np.clip(h_map * w, 0, None) / 3600.0)
        sys_ = _s(vs_raw, "SYSBP")
        dia = _s(vs_raw, "DIABP")
        hr = _s(vs_raw, "HRTRATE")
        gap = sys_ - dia
        vs["HRTRATE"] = hr
        vs["DIABP"] = dia
        vs["SYSBP"] = sys_
        vs["PULSE_PRESSURE"] = gap
        vs["MEAN_AP"] = dia + gap / 3.0
        vs["SHOCK_INDEX"] = hr / sys_.replace(0, np.nan)
        vs["PP_RATIO"] = gap / sys_.replace(0, np.nan)
    vs_st = _traj_block(
        vs, "VSTESTDAY",
        ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"],
        "v_", ids, "v3",
    )
    st.update(vs_st)

    ecog_df = _day_filtered(tabs, "ECOG", "ECOGDAY", day_max)
    ecog_clean = pd.DataFrame({ID: ecog_df[ID] if ID in ecog_df else pd.Series(dtype=object),
                               "ECOGDAY": ecog_df["ECOGDAY"] if "ECOGDAY" in ecog_df else pd.Series(dtype=float),
                               "ECOG": _s(ecog_df, "ECOG")}) if len(ecog_df) else pd.DataFrame({ID: pd.Series(dtype=object), "ECOGDAY": pd.Series(dtype=float), "ECOG": pd.Series(dtype=float)})
    st.update(_traj_block(ecog_clean, "ECOGDAY", ["ECOG"], "e_", ids, "v3"))

    ecg_raw = _day_filtered(tabs, "ECG", "ECGDAY", day_max)
    ecg_clean = pd.DataFrame({ID: ecg_raw[ID] if ID in ecg_raw else pd.Series(dtype=object),
                              "ECGDAY": ecg_raw["ECGDAY"] if "ECGDAY" in ecg_raw else pd.Series(dtype=float)})
    if len(ecg_raw):
        qt = _s(ecg_raw, "QTINTERV")
        rr = _s(ecg_raw, "RRINTERV")
        rate = _s(ecg_raw, "EGHEARTRAT").where(_s(ecg_raw, "EGHEARTRAT") > 0)
        rr_sec = rr / 1000.0
        qtc_rr = qt / np.power(rr_sec.where(rr_sec > 0), 1.0 / 3.0)
        hr_sec = 60.0 / rate
        qtc_hr = qt / np.power(hr_sec, 1.0 / 3.0)
        ecg_clean["QTCF_R"] = _s(ecg_raw, "QTCFTIME").fillna(qtc_rr).fillna(qtc_hr).clip(300, 650)
        ecg_clean["QTINTERV"] = qt
        ecg_clean["RR_R"] = rr.fillna(60000.0 / rate).clip(300, 1800)
        ecg_clean["EGHEARTRAT"] = _s(ecg_raw, "EGHEARTRAT")
        ecg_clean["QTINTERCAT"] = _s(ecg_raw, "QTINTERCAT")
    st.update(_traj_block(ecg_clean, "ECGDAY",
                          ["QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT", "QTINTERCAT"],
                          "g_", ids, "v3"))

    # fused heart rate from VS + ECG
    hr_frames = []
    if len(vs) and "HRTRATE" in vs.columns:
        hr_frames.append(pd.DataFrame({ID: vs[ID], "DAY": vs["VSTESTDAY"], "FUSED_HR": vs["HRTRATE"]}).dropna(subset=["FUSED_HR"]))
    if len(ecg_clean) and "EGHEARTRAT" in ecg_clean.columns:
        hr_frames.append(pd.DataFrame({ID: ecg_clean[ID], "DAY": ecg_clean["ECGDAY"], "FUSED_HR": ecg_clean["EGHEARTRAT"]}).dropna(subset=["FUSED_HR"]))
    hr_all = pd.concat(hr_frames, ignore_index=True) if hr_frames else pd.DataFrame({ID: pd.Series(dtype=object), "DAY": pd.Series(dtype=float), "FUSED_HR": pd.Series(dtype=float)})
    st.update(_traj_block(hr_all, "DAY", ["FUSED_HR"], "v_", ids, "v3"))

    qs1_raw = _day_filtered(tabs, "QS1", "QSDAY", day_max)
    qs1_c = pd.DataFrame({ID: qs1_raw[ID] if ID in qs1_raw else pd.Series(dtype=object),
                          "QSDAY": qs1_raw["QSDAY"] if "QSDAY" in qs1_raw else pd.Series(dtype=float)})
    if len(qs1_raw):
        for k in (1, 2, 3):
            qs1_c[f"SCORE{k}"] = _s(qs1_raw, f"SCORE{k}")
        qs1_c["QS1_NET"] = qs1_c["SCORE2"] - qs1_c["SCORE3"]
        qs1_c["QS1_COMPOSITE"] = (qs1_c["SCORE1"] + qs1_c["SCORE2"] - qs1_c["SCORE3"]) / 3.0
    st.update(_traj_block(qs1_c, "QSDAY", ["SCORE1", "SCORE2", "SCORE3", "QS1_NET", "QS1_COMPOSITE"], "q_", ids, "v3"))

    qs2_raw = _day_filtered(tabs, "QS2", "QSDAY", day_max)
    qs2_c = pd.DataFrame({ID: qs2_raw[ID] if ID in qs2_raw else pd.Series(dtype=object),
                          "QSDAY": qs2_raw["QSDAY"] if "QSDAY" in qs2_raw else pd.Series(dtype=float)})
    if len(qs2_raw):
        for k in (4, 5):
            qs2_c[f"SCORE{k}"] = _s(qs2_raw, f"SCORE{k}")
        qs2_c["QS2_NET"] = qs2_c["SCORE5"] - qs2_c["SCORE4"]
    st.update(_traj_block(qs2_c, "QSDAY", ["SCORE4", "SCORE5", "QS2_NET"], "q_", ids, "v3"))

    def z(cname: str) -> pd.Series:
        v = st.get(cname)
        return v if v is not None else pd.Series(np.nan, index=ids, dtype=float)

    # extra composites on visits
    st["v_wpct_late"] = 100.0 * (z("v_WEIGHT_late") - z("v_WEIGHT_base")) / z("v_WEIGHT_base").replace(0, np.nan)
    st["v_wpct_last"] = 100.0 * (z("v_WEIGHT_last") - z("v_WEIGHT_first")) / z("v_WEIGHT_first").replace(0, np.nan)
    st["v_wloss_ge3"] = (st["v_wpct_last"] <= -3.0).astype(float).where(st["v_wpct_last"].notna())
    st["v_FUSED_SHOCK_mean"] = z("v_FUSED_HR_mean") / z("v_SYSBP_mean").replace(0, np.nan)
    st["v_FUSED_SHOCK_last"] = z("v_FUSED_HR_last") / z("v_SYSBP_last").replace(0, np.nan)
    st["e_worse"] = (z("e_ECOG_last") > z("e_ECOG_first")).astype(float).where(z("e_ECOG_last").notna())
    st["e_improved"] = (z("e_ECOG_last") < z("e_ECOG_first")).astype(float).where(z("e_ECOG_last").notna())
    st["e_ever_ge1"] = (z("e_ECOG_max") >= 1).astype(float).where(z("e_ECOG_max").notna())
    st["e_ever_ge2"] = (z("e_ECOG_max") >= 2).astype(float).where(z("e_ECOG_max").notna())

    for sfx in ("mean", "first", "last"):
        st[f"q_GLOBAL_RESERVE_{sfx}"] = (z(f"q_SCORE1_{sfx}") + z(f"q_SCORE2_{sfx}") + z(f"q_SCORE5_{sfx}") - z(f"q_SCORE3_{sfx}") - z(f"q_SCORE4_{sfx}")) / 5.0
    st["q_GLOBAL_RESERVE_delta"] = st["q_GLOBAL_RESERVE_last"] - st["q_GLOBAL_RESERVE_first"]
    st["q_FUNC_mean"] = (z("q_SCORE1_mean") + z("q_SCORE2_mean") + z("q_SCORE5_mean")) / 3.0
    st["q_SYMP_mean"] = 0.5 * (z("q_SCORE3_mean") + z("q_SCORE4_mean"))
    st["q_ecog_x_symp"] = (z("e_ECOG_last").fillna(0.5) + 0.5) * (st["q_SYMP_mean"] / 100.0)
    st["q_ecog_x_res"] = (z("e_ECOG_last").fillna(0.5) + 0.5) * (1.0 - st["q_FUNC_mean"] / 100.0)

    # --- prior therapies (history dates are negative days relative to baseline day 0 -> convert to days-ago >= 0)
    m = tabs.get("PriorMED", pd.DataFrame())
    m_ok = m is not None and len(m) > 0 and ID in m.columns
    if m_ok:
        mm = m.copy()
        mm[ID] = mm[ID].astype(str)
        start = pd.to_numeric(mm.get("PTMEDSTARTDAY", np.nan), errors="coerce")
        end = _endday_series(mm, "PTMEDENDDAY", day_max)
        pset = pd.to_numeric(mm.get("PTMEDSET", np.nan), errors="coerce")
        pnam = pd.to_numeric(mm.get("PTMEDNAM", np.nan), errors="coerce")
        preas = pd.to_numeric(mm.get("PTMEDREAS", np.nan), errors="coerce")
        pbresp = pd.to_numeric(mm.get("PTMEDBRESP", np.nan), errors="coerce")
        dur = (end - start).clip(lower=0)
        gid = mm[ID]

        def cnt(mask: pd.Series) -> pd.Series:
            return pd.Series(1.0, index=mm.index).where(mask, 0.0).groupby(gid).sum().reindex(ids).fillna(0.0)

        st["m_n"] = gid.groupby(gid).size().reindex(ids).fillna(0.0)
        st["m_has"] = (st["m_n"] > 0).astype(float)
        st["m_nclass"] = pnam.groupby(gid).nunique().reindex(ids).fillna(0.0)
        for k in range(1, 7):
            st[f"m_cls{k}"] = cnt(pnam == k)
            subk = (-start.where(pnam == k)).groupby(gid).max().reindex(ids)
            st[f"m_cls{k}_recency"] = _fade_series(subk, 730.0)
        for k in (1, 2, 3):
            st[f"m_set{k}"] = cnt(pset == k)
            subs = (-start.where(pset == k)).groupby(gid).max().reindex(ids)
            st[f"m_set{k}_recency"] = _fade_series(subs, 730.0)
        st["m_reas_prog"] = cnt(preas == 1)
        st["m_resp_pd"] = cnt(pbresp == 4)
        st["m_resp_best"] = pbresp.groupby(gid).min().reindex(ids)
        st["m_last_end"] = (-end.groupby(gid).max()).reindex(ids)
        st["m_first_start"] = (-start.groupby(gid).min()).reindex(ids)
        st["m_last_start"] = (-start.groupby(gid).max()).reindex(ids)
        st["m_total_dur"] = dur.groupby(gid).sum().reindex(ids).fillna(0.0)
        st["m_max_dur"] = dur.groupby(gid).max().reindex(ids).fillna(0.0)
        st["m_ongoing"] = (end.isna() | (end > 0)).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
        st["m_recent_met"] = ((pset == 3) & (start > -730)).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
    else:
        zeros_cols = ["m_n", "m_has", "m_nclass", "m_reas_prog", "m_resp_pd", "m_total_dur", "m_max_dur",
                      "m_ongoing", "m_recent_met"]
        for c in zeros_cols:
            st[c] = pd.Series(0.0, index=ids)
        st["m_resp_best"] = pd.Series(np.nan, index=ids)
        st["m_last_end"] = pd.Series(np.nan, index=ids)
        st["m_first_start"] = pd.Series(np.nan, index=ids)
        st["m_last_start"] = pd.Series(np.nan, index=ids)
        for k in range(1, 7):
            st[f"m_cls{k}"] = pd.Series(0.0, index=ids)
            st[f"m_cls{k}_recency"] = pd.Series(0.0, index=ids)
        for k in (1, 2, 3):
            st[f"m_set{k}"] = pd.Series(0.0, index=ids)
            st[f"m_set{k}_recency"] = pd.Series(0.0, index=ids)

    st["m_recency_start_365"] = _fade_series(st["m_last_start"], 365.0)
    st["m_recency_start_730"] = _fade_series(st["m_last_start"], 730.0)
    st["m_recency_start_1825"] = _fade_series(st["m_last_start"], 1825.0)
    st["m_recency_end_365"] = _fade_series(st["m_last_end"], 365.0)
    st["m_recency_end_1095"] = _fade_series(st["m_last_end"], 1095.0)
    st["m_endo_res"] = ((st["m_reas_prog"] > 0) | ((st["m_n"] > 0) & (st["m_last_end"] <= 365))).astype(float)
    st["m_endo_primary_res"] = ((st["m_set1"] > 0) & (st["m_first_start"] <= 730)).astype(float)
    dx_clip = dx_days.clip(lower=30.0)
    st["m_last_start_over_dx"] = st["m_last_start"] / dx_clip
    st["m_last_end_over_dx"] = st["m_last_end"] / dx_clip
    st["m_dur_over_dx"] = st["m_total_dur"] / dx_clip

    # PriorRAD
    r = tabs.get("PriorRAD", pd.DataFrame())
    if r is not None and len(r) > 0 and ID in r.columns:
        rr_df = r.copy()
        gid = rr_df[ID].astype(str)
        rstart = pd.to_numeric(rr_df.get("RADIOSTARTDAY", np.nan), errors="coerce")
        rend = _endday_series(rr_df, "RADIOENDDAY", day_max)
        rset = pd.to_numeric(rr_df.get("RADIOSET", np.nan), errors="coerce")
        st["r_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["r_last_end"] = (-rend.groupby(gid).max()).reindex(ids)
        st["r_last_start"] = (-rstart.groupby(gid).max()).reindex(ids)
        st["r_first_start"] = (-rstart.groupby(gid).min()).reindex(ids)
        for k in (1, 2, 3):
            st[f"r_set{k}"] = (pd.Series(1.0, index=rr_df.index).where(rset == k, 0.0)).groupby(gid).sum().reindex(ids).fillna(0.0)
            subs = (-rstart.where(rset == k)).groupby(gid).max().reindex(ids)
            st[f"r_set{k}_recency"] = _fade_series(subs, 730.0)
    else:
        st["r_n"] = pd.Series(0.0, index=ids)
        st["r_last_end"] = pd.Series(np.nan, index=ids)
        st["r_last_start"] = pd.Series(np.nan, index=ids)
        st["r_first_start"] = pd.Series(np.nan, index=ids)
        for k in (1, 2, 3):
            st[f"r_set{k}"] = pd.Series(0.0, index=ids)
            st[f"r_set{k}_recency"] = pd.Series(0.0, index=ids)
    st["r_recency_start_730"] = _fade_series(st["r_last_start"], 730.0)
    st["r_recency_end_730"] = _fade_series(st["r_last_end"], 730.0)

    # PriorSUR
    s = tabs.get("PriorSUR", pd.DataFrame())
    if s is not None and len(s) > 0 and ID in s.columns:
        ss_df = s.copy()
        gid = ss_df[ID].astype(str)
        sday = pd.to_numeric(ss_df.get("SURGERYDAY", np.nan), errors="coerce")
        sres = pd.to_numeric(ss_df.get("SURGERYRESIDIS", np.nan), errors="coerce")
        st["s_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["s_last"] = (-sday.groupby(gid).max()).reindex(ids)
        st["s_first"] = (-sday.groupby(gid).min()).reindex(ids)
        st["s_resid"] = (sres == 1).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
    else:
        st["s_n"] = pd.Series(0.0, index=ids)
        st["s_last"] = pd.Series(np.nan, index=ids)
        st["s_first"] = pd.Series(np.nan, index=ids)
        st["s_resid"] = pd.Series(0.0, index=ids)
    st["s_recency_730"] = _fade_series(st["s_last"], 730.0)

    st["n_prior_any"] = st["m_n"] + st["r_n"] + st["s_n"]
    st["p_hist_days"] = pd.concat([st["p_dx_days"], st["m_first_start"], st["r_first_start"], st["s_first"]], axis=1).max(axis=1)
    st["p_log_hist_days"] = np.log1p(st["p_hist_days"].clip(lower=0))

    latest = pd.concat([st["m_recency_start_730"], st["m_recency_end_365"], st["r_recency_start_730"], st["s_recency_730"]], axis=1)
    st["p_prior_max_recency"] = latest.max(axis=1)
    st["p_prior_mean_recency"] = pd.concat([latest, st["p_recency_rec_dx_1095"]], axis=1).mean(axis=1)
    st["p_fulv_x_pm"] = st["p_ther1"] * st["m_has"]
    st["p_fulv_x_pm_rec"] = st["p_ther1"] * st["m_recency_end_365"]
    st["p_liver_x_pm_rec"] = st["p_metaloc4"] * st["m_recency_start_730"]
    st["p_liver_x_grade"] = st["p_metaloc4"] * st["p_grade"].fillna(2.0)
    st["p_liver_x_pr_neg"] = st["p_metaloc4"] * (pr2 == 0).astype(float)
    st["p_liver_x_young"] = st["p_metaloc4"] * (age <= 2).astype(float)
    st["p_high_grade_x_pr_neg"] = ((st["p_grade"] >= 3) & (pr2 == 0)).astype(float)
    st["p_high_grade_x_pm_rec"] = (st["p_grade"] >= 3).astype(float) * st["m_recency_start_730"]
    st["p_prior_any_x_rec"] = np.log1p(st["n_prior_any"]) * st["p_prior_max_recency"]
    st["p_fulv_x_pm"] = st["p_ther1"] * st["m_has"]

    for src_c, dst_c in (("m_last_start", "m_log_last_start"), ("m_last_end", "m_log_last_end"),
                         ("r_last_start", "r_log_last_start"), ("r_last_end", "r_log_last_end"),
                         ("s_last", "s_log_last")):
        st[dst_c] = np.log1p(st[src_c].clip(lower=0))

    st["p_liver_x_ecog"] = st["p_metaloc4"] * (z("e_ECOG_last").fillna(0.5) + 0.5)
    st["p_ecog_x_shock"] = (z("e_ECOG_last").fillna(0.5) + 0.5) * st["v_FUSED_SHOCK_mean"]
    st["p_pp_over_age"] = st["v_PULSE_PRESSURE_mean"] / np.clip(age.to_numpy(dtype=float), 1.0, None)
    st["p_pp_over_age"] = pd.Series(st["p_pp_over_age"], index=ids)
    st["g_qtcf_ge450"] = (z("g_QTCF_R_max") >= 450.0).astype(float).where(z("g_QTCF_R_max").notna())

    # Totals kept ONLY so domain builder can reference them — NEVER in COMPACT_V3 selection list
    for tc in TOTALS:
        st[tc] = _base_s(base, ids, tc)

    out = pd.DataFrame(st, index=ids).reset_index(drop=True)
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    assert out.columns.is_unique
    return out


def select_usable_c3(F_tr: pd.DataFrame, min_nonzero: int = 10) -> list[str]:
    keep = []
    nrows = len(F_tr)
    thr = min(min_nonzero, max(1, nrows // 20))
    for c in COMPACT_V3_LIST:
        if c not in F_tr.columns:
            continue
        x = F_tr[c]
        if x.nunique(dropna=True) <= 1:
            continue
        mode_val = x.fillna(0).mode().iloc[0]
        if int((x.fillna(0) != mode_val).sum()) < thr:
            continue
        keep.append(c)
    return keep


# =============================================================================
# 2. fe_v1_plain (prvsiyan F1 table -> CORE1 / NOSCHED1 for kalidenaiarys recipe)
# =============================================================================
V1_VISIT_SPEC = [
    ("VS", "VS", "VSTESTDAY", "v_", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"]),
    ("ECOG", "ECOG", "ECOGDAY", "e_", ["ECOG"]),
    ("ECG", "ECG", "ECGDAY", "g_", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"]),
    ("QS1", "QS1", "QSDAY", "q_", ["SCORE1", "SCORE2", "SCORE3"]),
    ("QS2", "QS2", "QSDAY", "q_", ["SCORE4", "SCORE5"]),
]


def fe_v1_plain(base: pd.DataFrame, tabs: dict, day_max: float = 99.0) -> pd.DataFrame:
    ids = pd.Index(base[ID].astype(str).values)
    st: dict[str, pd.Series] = {}

    st["p_age"] = _base_s(base, ids, "AGEGROUP")
    st["p_meno"] = _base_s(base, ids, "MENOSTAT")
    st["p_eth_cauc"] = (_base_s(base, ids, "ETHNIC") == 1).astype(float)
    st["p_stageinit"] = _base_s(base, ids, "STAGEINIT")
    st["p_denovo"] = (st["p_stageinit"] == 8).astype(float).where(st["p_stageinit"].notna())
    st["p_stagebsl"] = _base_s(base, ids, "STAGEBSL")
    kd = _base_s(base, ids, "STAGEINITDAY")
    st["p_dx_days"] = -kd
    st["p_logdx"] = np.log1p((-kd).clip(lower=0))
    st["p_meta"] = _base_s(base, ids, "META")
    st["p_loc"] = _base_s(base, ids, "LOC")
    for k in range(1, 7):
        st[f"p_metaloc{k}"] = _base_s(base, ids, f"METALOC{k}")
    st["p_nmeta"] = pd.concat([st[f"p_metaloc{k}"] for k in range(1, 7)], axis=1).sum(axis=1, min_count=1)
    for k in range(1, 4):
        st[f"p_rec{k}"] = _base_s(base, ids, f"RECSTATUS{k}")
    grade = _base_s(base, ids, "HISTGRAD")
    st["p_grade"] = grade.mask(grade == 99)
    ae_rib = _base_s(base, ids, "AEACNRIB")
    st["p_ae_rib1"] = (ae_rib == 1).astype(float)
    st["p_ae_rib2"] = (ae_rib == 2).astype(float)
    for k in range(1, 6):
        st[f"p_ther{k}"] = _base_s(base, ids, f"THERAPY{k}")
    for tc in TOTALS:
        st[tc] = _base_s(base, ids, tc)
    for sc in SPARSE_BASE_COLS:
        st[sc] = _base_s(base, ids, sc).fillna(0.0)

    # Visit summaries (9 stats, prvsiyan naming v_HRTRATE_..., n_VS, n_VS_days)
    for label, tname, dcol, pref, vals in V1_VISIT_SPEC:
        t = _day_filtered(tabs, tname, dcol, day_max)
        vals_present = [v for v in vals if v in t.columns or v == "BMI"]
        t_use = t.copy()
        if label == "VS" and len(t_use):
            hmap = t_use[ID].map(t_use.groupby(ID)["HEIGHT"].median()) if "HEIGHT" in t_use else np.nan
            t_use["BMI"] = pd.to_numeric(t_use.get("WEIGHT"), errors="coerce") / (hmap / 100.0) ** 2
        if label == "ECG" and len(t_use):
            t_use["QTCFTIME"] = pd.to_numeric(t_use.get("QTCFTIME"), errors="coerce").clip(300, 650)
        # Always compute full spec vals (missing ones become NaN columns via _traj_block)
        st.update(_traj_block(t_use, dcol, vals, pref, ids, "prv"))
        g_all = t_use.groupby(ID) if len(t_use) and ID in t_use else None
        st[f"n_{label}"] = (g_all.size().reindex(ids).fillna(0.0).astype(float) if g_all is not None
                            else pd.Series(0.0, index=ids))
        st[f"n_{label}_days"] = (g_all[dcol].nunique().reindex(ids).fillna(0.0).astype(float) if g_all is not None
                                 else pd.Series(0.0, index=ids))

    st["v_wpct"] = 100.0 * (st["v_WEIGHT_late"] - st["v_WEIGHT_base"]) / st["v_WEIGHT_base"]
    st["v_wpct_last"] = 100.0 * (st["v_WEIGHT_last"] - st["v_WEIGHT_first"]) / st["v_WEIGHT_first"]
    st["e_worse"] = (st["e_ECOG_last"] > st["e_ECOG_first"]).astype(float).where(st["e_ECOG_last"].notna())

    # Prior blocks (mohsen/prvsiyan naming: m_last_start is positive days ago)
    m = tabs.get("PriorMED", pd.DataFrame())
    m_cnt_cols = ["m_n", "m_cls1", "m_cls2", "m_cls3", "m_cls4", "m_cls5", "m_cls6",
                  "m_set1", "m_set2", "m_set3", "m_reas_prog", "m_resp_pd", "m_ongoing", "m_recent_met"]
    if m is not None and len(m) > 0 and ID in m.columns:
        mm = m.copy()
        gid = mm[ID].astype(str)
        stt = pd.to_numeric(mm.get("PTMEDSTARTDAY", np.nan), errors="coerce")
        endd = _endday_series(mm, "PTMEDENDDAY", day_max)
        pnam = pd.to_numeric(mm.get("PTMEDNAM", np.nan), errors="coerce")
        pset = pd.to_numeric(mm.get("PTMEDSET", np.nan), errors="coerce")
        preas = pd.to_numeric(mm.get("PTMEDREAS", np.nan), errors="coerce")
        pbresp = pd.to_numeric(mm.get("PTMEDBRESP", np.nan), errors="coerce")

        def csum(mask):
            return (pd.Series(1.0, index=mm.index).where(mask, 0.0)).groupby(gid).sum().reindex(ids).fillna(0.0)

        st["m_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["m_nclass"] = pnam.groupby(gid).nunique().reindex(ids).astype(float)
        for k in range(1, 7):
            st[f"m_cls{k}"] = csum(pnam == k)
        for k in (1, 2, 3):
            st[f"m_set{k}"] = csum(pset == k)
        st["m_reas_prog"] = csum(preas == 1)
        st["m_resp_pd"] = csum(pbresp == 4)
        st["m_resp_best"] = pbresp.groupby(gid).min().reindex(ids)
        st["m_last_end"] = (-endd.groupby(gid).max()).reindex(ids)
        st["m_first_start"] = (-stt.groupby(gid).min()).reindex(ids)
        st["m_last_start"] = (-stt.groupby(gid).max()).reindex(ids)
        st["m_ongoing"] = csum(endd.isna() | (endd > 0))
        st["m_recent_met"] = csum((pset == 3) & (stt > -730))
    else:
        for c in m_cnt_cols + ["m_nclass"]:
            st[c] = pd.Series(0.0, index=ids)
        for c in ["m_resp_best", "m_last_end", "m_first_start", "m_last_start"]:
            st[c] = pd.Series(np.nan, index=ids)

    r = tabs.get("PriorRAD", pd.DataFrame())
    if r is not None and len(r) > 0 and ID in r.columns:
        rr_df = r.copy()
        gid = rr_df[ID].astype(str)
        rst = pd.to_numeric(rr_df.get("RADIOSTARTDAY", np.nan), errors="coerce")
        rend = _endday_series(rr_df, "RADIOENDDAY", day_max)
        rset = pd.to_numeric(rr_df.get("RADIOSET", np.nan), errors="coerce")
        rloc = pd.to_numeric(rr_df.get("RADIOLOC", np.nan), errors="coerce")
        st["r_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["r_last_end"] = (-rend.groupby(gid).max()).reindex(ids)
        st["r_first_start"] = (-rst.groupby(gid).min()).reindex(ids)
        for k in range(1, 7):
            st[f"r_loc{k}"] = (pd.Series(1.0, index=rr_df.index).where(rloc == k, 0.0)).groupby(gid).sum().reindex(ids).fillna(0.0)
        for k in (1, 2, 3):
            st[f"r_set{k}"] = (pd.Series(1.0, index=rr_df.index).where(rset == k, 0.0)).groupby(gid).sum().reindex(ids).fillna(0.0)
    else:
        st["r_n"] = pd.Series(0.0, index=ids)
        st["r_last_end"] = pd.Series(np.nan, index=ids)
        st["r_first_start"] = pd.Series(np.nan, index=ids)
        for k in range(1, 7):
            st[f"r_loc{k}"] = pd.Series(0.0, index=ids)
        for k in (1, 2, 3):
            st[f"r_set{k}"] = pd.Series(0.0, index=ids)

    s = tabs.get("PriorSUR", pd.DataFrame())
    if s is not None and len(s) > 0 and ID in s.columns:
        ss_df = s.copy()
        gid = ss_df[ID].astype(str)
        sd = pd.to_numeric(ss_df.get("SURGERYDAY", np.nan), errors="coerce")
        sr = pd.to_numeric(ss_df.get("SURGERYRESIDIS", np.nan), errors="coerce")
        st["s_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["s_last"] = (-sd.groupby(gid).max()).reindex(ids)
        st["s_first"] = (-sd.groupby(gid).min()).reindex(ids)
        st["s_resid"] = (sr == 1).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
        st["s_resid_unk"] = (sr == 99).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
    else:
        st["s_n"] = pd.Series(0.0, index=ids)
        st["s_last"] = pd.Series(np.nan, index=ids)
        st["s_first"] = pd.Series(np.nan, index=ids)
        st["s_resid"] = pd.Series(0.0, index=ids)
        st["s_resid_unk"] = pd.Series(0.0, index=ids)

    st["n_prior_any"] = st["m_n"] + st["r_n"] + st["s_n"]
    st["p_hist_days"] = pd.concat([st["p_dx_days"], st["m_first_start"], st["r_first_start"], st["s_first"]], axis=1).max(axis=1)

    out = pd.DataFrame(st, index=ids).reset_index(drop=True)
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    assert out.columns.is_unique
    return out


def usable_v1_columns(F: pd.DataFrame, least: int = 10) -> list[str]:
    keep = []
    n = len(F)
    thr = min(least, max(1, n // 20))
    for c in F.columns:
        s = F[c]
        if s.nunique(dropna=True) <= 1:
            continue
        mode_v = s.fillna(0).value_counts().iloc[0] if len(s.fillna(0).value_counts()) else 0
        # exact prvsiyan: nunique() > 1 and (n - count_of_fill0_mode) >= least
        n1 = F[c].nunique()
        top = int(F[c].fillna(0).value_counts().iloc[0]) if n > 0 else 0
        if n1 > 1 and (n - top) >= thr:
            keep.append(c)
    return keep


# =============================================================================
# 3. fe_mohsen (Mohsen's curated + recency + D_ domain features)
# =============================================================================
MOHSEN_CURATED = [
    "AGEGROUP", "MENOSTAT", "n_metasites", "de_novo", "log_dx_yrs", "STAGEBSL", "HISTGRAD_c",
    "LOC", "THERAPY1", "THERAPY2", "THERAPY3",
] + [f"METALOC{i}" for i in range(1, 7)] + [f"RECSTATUS{i}" for i in range(1, 4)] + [
    "log_rec_med", "log_rec_rad", "log_rec_sur", "prior_within_1y", "PM_n", "PM_n_prog",
    "relapse_2y", "relapse_5y", "log_rec_endo", "PM_cls5_n", "PM_best_resp", "PM_any_PD",
    "RAD_n", "SUR_n",
    "ECOG_ECOG_first", "ECOG_ECOG_last", "ECOG_ECOG_max",
    "VS_SYSBP_mean", "VS_DIABP_mean", "VS_HRTRATE_mean", "VS_BMI_first", "VS_weight_pctchg",
    "ECG_RRINTERV_mean", "ECG_QTCFTIME_mean", "ECG_EGHEARTRAT_mean",
    "QS1_SCORE1_first", "QS1_SCORE2_first", "QS1_SCORE3_first",
    "QS1_SCORE1_last", "QS1_SCORE2_last", "QS1_SCORE3_last",
    "QS2_SCORE4_first", "QS2_SCORE5_first", "QS2_SCORE4_last", "QS2_SCORE5_last",
    "SAECOUNT", "CTCCOUNT", "CMCOUNT", "MHCOUNT", "AEACNRIB",
]
MOHSEN_COUNTS = ("SAECOUNT", "CTCCOUNT", "CMCOUNT", "MHCOUNT", "AEACNRIB", "AEACNRIB1", "AEACNRIB2")
MOHSEN_SCHED_RE = re.compile(r"^(VS|ECOG|ECG|QS1|QS2)_(n|lastday)$")
MOHSEN_DETAIL_RE = re.compile(r"^(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_\d+$")


def _m_long_store(df: pd.DataFrame, day_col: str, vals: list[str], prefix: str, idx: pd.Index) -> dict[str, pd.Series]:
    """Mohsen _long_summary exact logic on a fixed patient index idx."""
    st: dict[str, pd.Series] = {}
    stats = ("first", "last", "mean", "min", "max", "delta", "base", "late", "dlate", "slope")
    if df is not None and len(df) > 0 and day_col in df.columns:
        dff = df[[ID, day_col] + [c for c in vals if c in df.columns]].copy()
        dff[day_col] = pd.to_numeric(dff[day_col], errors="coerce")
        dff = dff.sort_values([ID, day_col], kind="mergesort")
        g = dff.groupby(ID)
        gsize = g.size()
        glastday = g[day_col].max()
        for c in vals:
            ks = [f"{prefix}_{c}_{s}" for s in stats]
            if c in dff.columns:
                s = g[c]
                first = s.first()
                last = s.last()
                smap = {
                    "first": first, "last": last, "mean": s.mean(), "min": s.min(), "max": s.max(),
                    "delta": last - first,
                }
                d = dff[[ID, day_col, c]].dropna()
                if len(d):
                    early = d[d[day_col] <= 14].assign(_k=lambda z: np.where(z[day_col] <= 0, -z[day_col], 1000 + z[day_col]))
                    bse = early.sort_values([ID, "_k"]).groupby(ID)[c].first()
                    late = d[d[day_col] >= 56].groupby(ID)[c].last()
                    smap["base"] = bse
                    smap["late"] = late
                    smap["dlate"] = late - bse
                    x, yv = d[day_col].astype(float), d[c].astype(float)
                    S = pd.DataFrame({ID: d[ID].values, "x": x.values, "y": yv.values, "xx": (x * x).values, "xy": (x * yv).values}).groupby(ID).sum()
                    nn = d.groupby(ID).size()
                    den = nn * S["xx"] - S["x"] ** 2
                    smap["slope"] = ((nn * S["xy"] - S["x"] * S["y"]) / den.where(den > 1e-9)) * 30.0
                else:
                    for kk in ("base", "late", "dlate", "slope"):
                        smap[kk] = pd.Series(np.nan, index=g.size().index)
                for sk in stats:
                    st[f"{prefix}_{c}_{sk}"] = pd.Series(smap[sk]).reindex(idx).astype(float)
            else:
                for k in ks:
                    st[k] = pd.Series(np.nan, index=idx)
        st[f"{prefix}_n"] = gsize.reindex(idx).astype(float)
        st[f"{prefix}_lastday"] = glastday.reindex(idx).astype(float)
        return st
    # empty fallback
    for c in vals:
        for s in stats:
            st[f"{prefix}_{c}_{s}"] = pd.Series(np.nan, index=idx)
    st[f"{prefix}_n"] = pd.Series(0.0, index=idx)
    st[f"{prefix}_lastday"] = pd.Series(np.nan, index=idx)
    return st


def fe_mohsen(base: pd.DataFrame, tabs: dict, day_max: float = 99.0) -> pd.DataFrame:
    ids = pd.Index(base[ID].astype(str).values)
    st: dict[str, pd.Series] = {}

    # baseline columns (drop targets; USUBJID is the row id)
    for c in BASE_FEATURE_COLS:
        st[c] = _base_s(base, ids, c)

    sparse = [c for c in BASE_FEATURE_COLS if MOHSEN_DETAIL_RE.match(c)]
    for c in sparse:
        st[c] = st[c].fillna(0.0)

    def c(name):
        return st.get(name, pd.Series(np.nan, index=ids, dtype=float))

    st["AEACNRIB1"] = (c("AEACNRIB") == 1).astype(float)
    st["AEACNRIB2"] = (c("AEACNRIB") == 2).astype(float)
    st["n_metasites"] = pd.concat([c(f"METALOC{i}") for i in range(1, 7)], axis=1).sum(axis=1)
    st["stage_shift"] = c("STAGEBSL") - c("STAGEINIT")
    st["de_novo"] = (c("STAGEINIT") == 8).astype(float)
    st["years_since_dx"] = -c("STAGEINITDAY") / 365.25
    st["HISTGRAD_c"] = c("HISTGRAD").where(c("HISTGRAD") != 99)
    st["ETHNIC_c"] = c("ETHNIC").where(c("ETHNIC") < 97)
    st["n_therapy"] = pd.concat([c(f"THERAPY{i}") for i in range(1, 6)], axis=1).sum(axis=1)
    st["endocrine_partner"] = np.select([c("THERAPY1") == 1, c("THERAPY2") == 1, c("THERAPY3") == 1], [1, 2, 3], 0)
    st["endocrine_partner"] = pd.Series(st["endocrine_partner"], index=ids, dtype=float)

    # VS
    vs = _day_filtered(tabs, "VS", "VSTESTDAY", day_max)
    vs_use = pd.DataFrame()
    if len(vs):
        vs_use = vs.copy()
        vs_use["WEIGHT"] = pd.to_numeric(vs_use["WEIGHT"], errors="coerce")
        vs_use["BMI"] = vs_use["WEIGHT"] / (pd.to_numeric(vs_use["HEIGHT"], errors="coerce") / 100.0) ** 2
        vs_use.loc[(vs_use["BMI"] < 12) | (vs_use["BMI"] > 70), "BMI"] = np.nan
    st.update(_m_long_store(vs_use, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"], "VS", ids))
    st["VS_weight_pctchg"] = st["VS_WEIGHT_delta"] / st["VS_WEIGHT_first"]

    st.update(_m_long_store(_day_filtered(tabs, "ECOG", "ECOGDAY", day_max), "ECOGDAY", ["ECOG"], "ECOG", ids))

    ecg = _day_filtered(tabs, "ECG", "ECGDAY", day_max)
    if len(ecg):
        ecg = ecg.assign(QTCFTIME=pd.to_numeric(ecg.get("QTCFTIME", np.nan), errors="coerce").clip(300, 650))
    st.update(_m_long_store(ecg, "ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"], "ECG", ids))
    st.update(_m_long_store(_day_filtered(tabs, "QS1", "QSDAY", day_max), "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "QS1", ids))
    st.update(_m_long_store(_day_filtered(tabs, "QS2", "QSDAY", day_max), "QSDAY", ["SCORE4", "SCORE5"], "QS2", ids))

    # PriorMED
    pm = tabs.get("PriorMED", pd.DataFrame())
    pm_cols_num = ["PM_n_classes", "PM_best_resp", "PM_any_PD", "PM_first_day", "PM_last_end", "PM_ongoing"] + [f"PM_cls{k}" for k in range(1, 7)]
    pm_zero_cols = ["PM_n", "PM_n_prog", "PM_n_other_setting", "PM_cls1", "PM_cls2", "PM_cls3", "PM_cls4", "PM_cls5", "PM_cls6"]
    if pm is not None and len(pm) > 0 and ID in pm.columns:
        pmx = pm.copy()
        gid = pmx[ID].astype(str)
        start = pd.to_numeric(pmx.get("PTMEDSTARTDAY", np.nan), errors="coerce")
        end = _endday_series(pmx, "PTMEDENDDAY", day_max)
        nam = pd.to_numeric(pmx.get("PTMEDNAM", np.nan), errors="coerce")
        pset = pd.to_numeric(pmx.get("PTMEDSET", np.nan), errors="coerce")
        reas = pd.to_numeric(pmx.get("PTMEDREAS", np.nan), errors="coerce")
        bresp = pd.to_numeric(pmx.get("PTMEDBRESP", np.nan), errors="coerce")

        st["PM_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["PM_n_classes"] = nam.groupby(gid).nunique().reindex(ids).astype(float)
        st["PM_n_prog"] = (reas == 1).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
        st["PM_best_resp"] = bresp.groupby(gid).min().reindex(ids)
        st["PM_any_PD"] = (bresp == 4).astype(float).groupby(gid).max().reindex(ids)
        st["PM_n_other_setting"] = (pset == 3).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
        st["PM_first_day"] = start.groupby(gid).min().reindex(ids)
        st["PM_last_end"] = end.groupby(gid).max().reindex(ids)
        st["PM_ongoing"] = end.isna().astype(float).groupby(gid).max().reindex(ids)
        for k in range(1, 7):
            st[f"PM_cls{k}"] = (nam == k).astype(float).groupby(gid).max().reindex(ids)
    else:
        for cc in pm_zero_cols:
            st[cc] = pd.Series(0.0, index=ids)
        for cc in ["PM_n_classes", "PM_best_resp", "PM_any_PD", "PM_first_day", "PM_last_end", "PM_ongoing"]:
            st[cc] = pd.Series(np.nan, index=ids)
    for cc in ("PM_n", "PM_n_prog", "PM_n_other_setting"):
        st[cc] = st[cc].fillna(0.0)

    # PriorRAD
    pr = tabs.get("PriorRAD", pd.DataFrame())
    if pr is not None and len(pr) > 0 and ID in pr.columns:
        prx = pr.copy()
        gid = prx[ID].astype(str)
        rstart = pd.to_numeric(prx.get("RADIOSTARTDAY", np.nan), errors="coerce")
        rset = pd.to_numeric(prx.get("RADIOSET", np.nan), errors="coerce")
        rloc = pd.to_numeric(prx.get("RADIOLOC", np.nan), errors="coerce")
        st["RAD_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["RAD_last_day"] = rstart.groupby(gid).max().reindex(ids)
        st["RAD_n_other_setting"] = (rset == 3).astype(float).groupby(gid).sum().reindex(ids).fillna(0.0)
        for k in range(1, 7):
            st[f"RAD_loc{k}"] = (rloc == k).astype(float).groupby(gid).max().reindex(ids)
    else:
        st["RAD_n"] = pd.Series(0.0, index=ids)
        st["RAD_last_day"] = pd.Series(np.nan, index=ids)
        st["RAD_n_other_setting"] = pd.Series(0.0, index=ids)
        for k in range(1, 7):
            st[f"RAD_loc{k}"] = pd.Series(np.nan, index=ids)
    st["RAD_n"] = st["RAD_n"].fillna(0.0)
    st["RAD_n_other_setting"] = st["RAD_n_other_setting"].fillna(0.0)

    # PriorSUR
    ps = tabs.get("PriorSUR", pd.DataFrame())
    if ps is not None and len(ps) > 0 and ID in ps.columns:
        psx = ps.copy()
        gid = psx[ID].astype(str)
        sday = pd.to_numeric(psx.get("SURGERYDAY", np.nan), errors="coerce")
        sres = pd.to_numeric(psx.get("SURGERYRESIDIS", np.nan), errors="coerce")
        st["SUR_n"] = gid.value_counts().reindex(ids).fillna(0.0).astype(float)
        st["SUR_last_day"] = sday.groupby(gid).max().reindex(ids)
        st["SUR_resid"] = (sres == 1).astype(float).groupby(gid).max().reindex(ids)
    else:
        st["SUR_n"] = pd.Series(0.0, index=ids)
        st["SUR_last_day"] = pd.Series(np.nan, index=ids)
        st["SUR_resid"] = pd.Series(np.nan, index=ids)
    st["SUR_n"] = st["SUR_n"].fillna(0.0)

    # Treatment-history recency (exact mohsen)
    if pm is not None and len(pm) > 0 and ID in pm.columns:
        pmx2 = pm.copy()
        stt2 = pd.to_numeric(pmx2.get("PTMEDSTARTDAY", np.nan), errors="coerce")
        end2 = _endday_series(pmx2, "PTMEDENDDAY", day_max)
        pset2 = pd.to_numeric(pmx2.get("PTMEDSET", np.nan), errors="coerce")
        pnam2 = pd.to_numeric(pmx2.get("PTMEDNAM", np.nan), errors="coerce")
        pmx2["_eos"] = end2.fillna(0.0).where(end2.notna() | stt2.isna(), 0.0)
        gid2 = pmx2[ID].astype(str)
        st["PM_recent_any"] = pmx2["_eos"].groupby(gid2).max().reindex(ids)
        st["PM_recent_start"] = stt2.groupby(gid2).max().reindex(ids)
        adv_mask = pset2 == 3
        st["PM_adv_n"] = adv_mask.astype(float).groupby(gid2).sum().reindex(ids).fillna(0.0)
        st["PM_adv_recent"] = pmx2["_eos"].where(adv_mask).groupby(gid2).max().reindex(ids)
    else:
        for cc in ("PM_recent_any", "PM_recent_start", "PM_adv_recent"):
            st[cc] = pd.Series(np.nan, index=ids)
        st["PM_adv_n"] = pd.Series(0.0, index=ids)
    st["PM_adv_n"] = st["PM_adv_n"].fillna(0.0)

    old = -20000.0
    st["rec_med"] = st["PM_recent_any"].fillna(old)
    st["rec_med_start"] = st["PM_recent_start"].fillna(old)
    st["rec_med_adv"] = st["PM_adv_recent"].fillna(old)
    st["rec_rad"] = st["RAD_last_day"].fillna(old)
    st["rec_sur"] = st["SUR_last_day"].fillna(old)
    st["rec_any"] = pd.concat([st["rec_med"], st["rec_rad"], st["rec_sur"]], axis=1).max(axis=1)
    st["prior_within_1y"] = (st["rec_med"] > -365).astype(float)
    st["log_rec_med"] = -np.log1p(-st["rec_med"].clip(upper=0))
    st["log_rec_rad"] = -np.log1p(-st["rec_rad"].clip(upper=0))
    st["log_rec_sur"] = -np.log1p(-st["rec_sur"].clip(upper=0))
    st["log_rec_any"] = -np.log1p(-st["rec_any"].clip(upper=0))
    st["log_dx_yrs"] = np.log1p(st["years_since_dx"].clip(lower=0))

    nd = st["de_novo"] == 0
    st["relapse_2y"] = ((st["rec_med"] > -730) & nd).astype(float)
    st["relapse_5y"] = ((st["rec_med"] > -1826) & nd).astype(float)
    if pm is not None and len(pm) > 0 and ID in pm.columns:
        pmx3 = pm.copy()
        end3 = _endday_series(pmx3, "PTMEDENDDAY", day_max)
        pnam3 = pd.to_numeric(pmx3.get("PTMEDNAM", np.nan), errors="coerce")
        gid3 = pmx3[ID].astype(str)
        emask = pnam3.isin([1, 2, 3, 4])
        # mohsen: endo["end"] = end.fillna(0); groupby.max() over endo rows only
        endo_end_ser = end3[emask.to_numpy()].fillna(0.0)
        endo_ids = gid3[emask.to_numpy()]
        st["PM_endo_end"] = endo_end_ser.groupby(endo_ids).max().reindex(ids)
        st["PM_cls5_n"] = (pnam3 == 5).astype(float).groupby(gid3).sum().reindex(ids)
    else:
        st["PM_endo_end"] = pd.Series(np.nan, index=ids)
        st["PM_cls5_n"] = pd.Series(np.nan, index=ids)
    st["log_rec_endo"] = -np.log1p(-st["PM_endo_end"].fillna(old).clip(upper=0))
    st["PM_cls5_n"] = st["PM_cls5_n"].fillna(0.0)

    # D_ domain features (exact mohsen domain_features)
    D: dict[str, pd.Series] = {}

    def fade(day_ser: pd.Series, tau: float) -> pd.Series:
        return (1.0 / (1.0 + (-day_ser).clip(lower=0) / tau)).fillna(0.0)

    def flag(m_: pd.Series) -> pd.Series:
        return m_.astype(float)

    rec = st["de_novo"] == 0
    for tau in (365, 1095):
        D[f"D_fade_med_end_{tau}"] = fade(st["PM_recent_any"], tau)
        D[f"D_fade_med_start_{tau}"] = fade(st["PM_recent_start"], tau)
        D[f"D_fade_dx_{tau}"] = fade(st["STAGEINITDAY"].where(rec), tau)
    D["D_fade_rad"] = fade(st["RAD_last_day"], 730)
    D["D_fade_sur"] = fade(st["SUR_last_day"], 730)
    D["D_fade_max"] = pd.concat([D["D_fade_med_end_365"], D["D_fade_med_start_365"], D["D_fade_rad"], D["D_fade_sur"]], axis=1).max(axis=1)
    D["D_endo_res"] = flag((st["PM_n_prog"] > 0) | ((st["PM_n"] > 0) & (st["rec_med"] > -365)))
    D["D_early_relapse"] = flag((rec) & (st["years_since_dx"] < 5))
    liver = flag(st["METALOC4"] == 1)
    prneg = flag(st["RECSTATUS2"] == 0)
    young = flag(st["AGEGROUP"] <= 2)
    D["D_lv_recurrent"] = liver * (rec.astype(float))
    D["D_lv_ecog"] = liver * (st["ECOG_ECOG_last"].fillna(0.5) + 0.5)
    D["D_lv_grade"] = liver * st["HISTGRAD_c"].fillna(2)
    D["D_lv_prneg"] = liver * prneg
    D["D_lv_young"] = liver * young
    D["D_lv_recency"] = liver * D["D_fade_med_start_365"]
    D["D_lv_multi"] = liver * flag(st["n_metasites"] >= 2)
    D["D_visceral_n"] = pd.concat([st[f"METALOC{k}"] for k in (1, 3, 4, 5)], axis=1).sum(axis=1)
    D["D_bone_only"] = flag((st["METALOC2"] == 1) & (st["n_metasites"] == 1))
    D["D_prneg"] = (st["RECSTATUS2"] == 0).astype(float).where(st["RECSTATUS2"].notna())
    D["D_high"] = (st["HISTGRAD_c"] >= 3).astype(float).where(st["HISTGRAD_c"].notna())
    D["D_high_prneg"] = D["D_high"].fillna(0.0) * prneg
    D["D_young"] = young
    D["D_young_pre"] = young * flag(st["MENOSTAT"] == 1)
    st.update(D)

    out = pd.DataFrame(st, index=ids).reset_index(drop=True)
    for cc in out.columns:
        out[cc] = pd.to_numeric(out[cc], errors="coerce").astype(float)
    assert out.columns.is_unique
    return out


def select_mohsen_cols(F_tr: pd.DataFrame, featset: str) -> list[str]:
    """Exact Mohsen `select_columns` logic using ONLY training-fold data for filtering."""
    cols = [c for c in F_tr.columns if c != "STUDYTYPE" and F_tr[c].nunique(dropna=True) > 1]
    dom = [c for c in cols if c.startswith("D_")]
    cols_no_d = [c for c in cols if not c.startswith("D_")]
    if featset == "dom_nocount":
        return [c for c in MOHSEN_CURATED if c in cols_no_d and c not in MOHSEN_COUNTS] + dom
    if featset == "noschedcore_dom":
        return [c for c in cols_no_d if not MOHSEN_SCHED_RE.match(c) and not MOHSEN_DETAIL_RE.match(c) and c not in MOHSEN_COUNTS] + dom
    if featset == "curated_nocount":
        return [c for c in MOHSEN_CURATED if c in cols_no_d and c not in MOHSEN_COUNTS]
    raise ValueError(featset)
