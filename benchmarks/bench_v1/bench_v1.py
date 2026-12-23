"""Private non-submitting benchmark for novartis-breastcancer (Kaggle offline script).

SAFETY / RULES:
- Never calls competition_submit* or competition_submit_code. Never writes submission.csv.
- Never prints or writes USUBJID values, patient rows, or per-patient predictions.
  Output is ONLY /kaggle/working/bench_results.json containing aggregate statistics:
  environment versions, schema column names (constant-column names only), counts, quantiles,
  and aggregate OOF C-indices / timings.
- Never guesses unmasked names for masked METALOC1..6, RECSTATUS1..3 or PTMEDNAM 1..6
  (they are used only as numbered indicators/sums as plain model inputs, per C(13)(c)
  clarification in topic 771591). Explicit non-masked codes from official data.md ARE used:
  THERAPY1..4, STAGEINIT/STAGEBSL (8=Stage IV), HISTGRAD (99=unknown), ETHNIC, MENOSTAT,
  META, LOC, AEACNRIB, PTMEDSET (1/2/3), PTMEDBRESP (1..4), PTMEDREAS (1/2),
  RADIOLOC (1..6), RADIOSET (1..3), SURGERYRESIDIS (0/1/98/99).
"""
from __future__ import annotations

import glob
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

T_START = time.time()
SELFTEST = os.environ.get("BENCH_SELFTEST", "0") == "1"
OUT_PATH = os.environ.get(
    "BENCH_OUT",
    "/tmp/selftest_bench_results.json" if SELFTEST else "/kaggle/working/bench_results.json",
)
CPU_COUNT = os.cpu_count() or 4
THREADS = max(2, min(4, CPU_COUNT))

ID = "USUBJID"
VISIT_TABLES = {
    "VS": ("v_", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT"),
    "ECOG": ("e_", "ECOGDAY", "ECOG"),
    "ECG": ("g_", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT"),
    "QS1": ("q1_", "QSDAY", "SCORE1 SCORE2 SCORE3"),
    "QS2": ("q2_", "QSDAY", "SCORE4 SCORE5"),
}
PRIOR_TABLES = ("PriorMED", "PriorRAD", "PriorSUR")
TOTALS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
SPARSE_PREFIXES = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")

RESULTS = {"selftest": SELFTEST, "status": "started"}


def save_results():
    RESULTS["elapsed_s"] = round(time.time() - T_START, 1)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=1, default=float, allow_nan=True)
    os.replace(tmp, OUT_PATH)


def log(msg):
    print(f"[bench {time.time() - T_START:7.1f}s] {msg}", flush=True)


def find_root():
    places = [
        "/kaggle/input/competitions/novartis-breastcancer",
        "/kaggle/input/novartis-breastcancer",
        *map(os.path.dirname, sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))),
    ]
    good = []
    for p in places:
        if not p or not os.path.isfile(f"{p}/train.csv") or not os.path.isfile(f"{p}/test.csv"):
            continue
        if p in good:
            continue
        has_long = any(
            os.path.isfile(f"{p}/train/{t}.csv") or os.path.isfile(f"{p}/train/{t.upper()}.csv")
            for t in ("VS", "ECOG")
        )
        good.append(p)
        if has_long:
            return os.path.abspath(p)
    if good:
        return os.path.abspath(good[0])
    raise FileNotFoundError("no competition root with train.csv and test.csv found")


def load_split(root, split):
    def read(name):
        for cand in (f"{root}/{split}/{name}.csv", f"{root}/{split}_{name}.csv"):
            if os.path.isfile(cand):
                return name, pd.read_csv(cand)
        return name, pd.DataFrame({ID: []})

    with ThreadPoolExecutor(8) as pool:
        res = dict(pool.map(read, (*VISIT_TABLES.keys(), *PRIOR_TABLES)))
    return pd.read_csv(f"{root}/{split}.csv"), res


# ==============================================================================
# Harrell's C via comparable pairs (higher risk = earlier progression)
# ==============================================================================
class PairEngine:
    def __init__(self, T, E):
        T, E = np.asarray(T, float), np.asarray(E, bool)
        first = np.flatnonzero(E)
        later = T[first][:, None] < T
        same = (T[first][:, None] == T) & ~E
        row, self.j = np.nonzero(later | same)
        self.i = first[row]

    def __call__(self, risk):
        risk = np.asarray(risk, float)
        if len(self.i) == 0:
            return 0.5
        a, b = risk[self.i], risk[self.j]
        return float((np.count_nonzero(a > b) + 0.5 * np.count_nonzero(a == b)) / len(a))


def cindex(T, E, risk):
    return PairEngine(T, E)(risk)


def rank01(r):
    from scipy.stats import rankdata

    return rankdata(np.asarray(r, float)) / max(len(r), 1)


def make_folds(T, E, k=5, repeats=3, seed=2026):
    T, E = np.asarray(T), np.asarray(E)
    layer = 4 * E.astype(int) + np.digitize(T, np.quantile(T, [0.25, 0.5, 0.75]))
    plan = []
    for r in range(repeats):
        rng, part = np.random.default_rng(seed + r), np.zeros(len(T), int)
        for s in np.unique(layer):
            rows = rng.permutation(np.flatnonzero(layer == s))
            part[rows] = (np.arange(len(rows)) + rng.integers(k)) % k
        plan += [(r, np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(k)]
    return plan


# ==============================================================================
# Feature engineering (documented non-masked codes only)
# ==============================================================================
def patient_clean(base):
    b = base.set_index(ID)
    grade = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))
    sites = [f"METALOC{k}" for k in range(1, 7)]
    recs = [f"RECSTATUS{k}" for k in range(1, 4)]
    dx_days = (-b.STAGEINITDAY).clip(lower=0)
    A = pd.DataFrame(
        dict(
            p_age=b.AGEGROUP.astype(float),
            p_age_young=(b.AGEGROUP == 1).astype(float).where(b.AGEGROUP.notna()),
            p_age_elder=(b.AGEGROUP >= 4).astype(float).where(b.AGEGROUP.notna()),
            p_premeno=(b.MENOSTAT == 1).astype(float).where(b.MENOSTAT.notna()),
            p_postmeno=(b.MENOSTAT == 2).astype(float).where(b.MENOSTAT.notna()),
            p_eth_cauc=(b.ETHNIC == 1).astype(float).where(b.ETHNIC.notna()),
            p_eth_asian=(b.ETHNIC == 3).astype(float).where(b.ETHNIC.notna()),
            p_st_init=b.STAGEINIT.astype(float),
            p_st_bsl=b.STAGEBSL.astype(float),
            p_denovo=(b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna()),
            p_st_iii=(b.STAGEINIT.between(5, 7)).astype(float).where(b.STAGEINIT.notna()),
            p_meta=b.META.astype(float),
            p_loc=b.LOC.astype(float),
            p_grade=grade.astype(float),
            p_grade_g3=(grade == 3).astype(float).where(grade.notna()),
            p_grade_unk=(b.HISTGRAD.isna() | (b.HISTGRAD == 99)).astype(float),
            p_dx_days=dx_days.astype(float),
            p_log_dx_y=np.log1p(dx_days / 365.25).astype(float),
            p_dx_le365=(dx_days <= 365).astype(float).where(b.STAGEINITDAY.notna()),
            p_dx_fade2y=(1.0 / (1.0 + dx_days / 730.0)).astype(float).where(b.STAGEINITDAY.notna()),
            p_dx_fade5y=(1.0 / (1.0 + dx_days / 1825.0)).astype(float).where(b.STAGEINITDAY.notna()),
        ),
        index=b.index,
    )
    for k in range(1, 7):
        A[f"p_site{k}"] = b[f"METALOC{k}"].astype(float)
    nsites = b[sites].sum(axis=1, min_count=1).astype(float)
    A["p_nsites"] = nsites
    A["p_nsites_ge2"] = (nsites >= 2).astype(float).where(nsites.notna())
    A["p_nsites_ge3"] = (nsites >= 3).astype(float).where(nsites.notna())
    for k in range(1, 4):
        A[f"p_rec{k}"] = b[f"RECSTATUS{k}"].astype(float)
    A["p_recsum"] = b[recs].sum(axis=1, min_count=1).astype(float)
    for k in (1, 2, 3, 4):
        A[f"p_ther{k}"] = b[f"THERAPY{k}"].astype(float)
    A["p_ther_et_sum"] = b[["THERAPY1", "THERAPY2", "THERAPY3"]].sum(axis=1, min_count=1).astype(float)
    A["p_ae_rib1"] = (b.AEACNRIB == 1).astype(float)
    A["p_ae_rib2"] = (b.AEACNRIB == 2).astype(float)
    return A


def prior_clean(tabs, ids):
    out = pd.DataFrame(index=pd.Index(ids, name=ID))
    med = tabs["PriorMED"]
    rad = tabs["PriorRAD"]
    sur = tabs["PriorSUR"]

    cols = {}

    def setc(name, s, fill=None):
        if isinstance(s, (np.ndarray, list)):
            arr = np.asarray(s, dtype=float)
            if fill is not None:
                arr = np.where(np.isnan(arr), float(fill), arr)
            cols[name] = arr
            return
        s = s.reindex(ids)
        if fill is not None:
            s = s.fillna(fill)
        cols[name] = s.astype(float).values

    if len(med):
        m0 = med[med.PTMEDSTARTDAY <= 0]
        end = m0.PTMEDENDDAY
        # PTMEDENDDAY / PTMEDBRESP / PTMEDREAS are blank when end > 99 (data.md).
        on_t = end.isna() | (end >= 0)
        n0 = m0.groupby(ID).size()
        on_any = on_t.groupby(m0[ID]).any()
        max_end_neg = m0[end < 0].groupby(ID).PTMEDENDDAY.max()
        # TFI = treatment-free interval (days since last prior regimen end before Day 0).
        tfi = pd.Series(np.nan, index=n0.index)
        done_before = n0.index.difference(n0.index[on_any.reindex(n0.index).fillna(False).values])
        tfi.loc[done_before] = -max_end_neg.reindex(done_before).fillna(0).values
        tfi.loc[n0.index[on_any.reindex(n0.index).fillna(False).values]] = 0.0
        tfi = tfi.reindex(ids)

        setc("m_n0", n0, 0.0)
        setc("m_has0", n0.reindex(ids).notna().astype(float), 0.0)
        setc("m_n_start_gt0", med[med.PTMEDSTARTDAY > 0].groupby(ID).size(), 0.0)
        setc("m_nclass0", m0.groupby(ID).PTMEDNAM.nunique(), 0.0)
        for k in range(1, 7):
            setc(f"m_cls{k}", (m0.PTMEDNAM == k).groupby(m0[ID]).sum(), 0.0)
        for s in (1, 2, 3):
            sub = m0[m0.PTMEDSET == s]
            setc(f"m_set{s}", sub.groupby(ID).size(), 0.0)
            setc(f"m_anyset{s}", (sub.groupby(ID).size() > 0).astype(float), 0.0)
            st = sub.groupby(ID).PTMEDSTARTDAY.max()
            setc(f"m_s{s}_laststart_days", -st)  # NaN when no rows in this setting

        setc("m_first_start_days", -m0.groupby(ID).PTMEDSTARTDAY.min())
        setc("m_last_start_days", -m0.groupby(ID).PTMEDSTARTDAY.max())
        setc("m_last_start_fade", 1.0 / (1.0 + (-m0.groupby(ID).PTMEDSTARTDAY.max()) / 365.25))
        setc("m_ongoing0", on_any.astype(float), 0.0)
        setc("m_n_endna", m0[end.isna()].groupby(ID).size(), 0.0)
        setc("m_tfi_days", tfi)
        setc("m_tfi_fade365", 1.0 / (1.0 + tfi / 365.25))
        # Clean disjoint TFI states: ongoing, ended <1y, 1-5y, >5y, no prior med0.
        has_n = pd.Series(n0.reindex(ids).fillna(0).values > 0, index=ids)
        ongoing_s = on_any.reindex(ids).astype(float).fillna(0.0).values.astype(bool)
        tfv = tfi.values
        setc("m_tfi_state_ongoing", has_n.values & ongoing_s, 0.0)
        setc("m_tfi_state_lt1y", has_n.values & (~ongoing_s) & (tfv <= 365), 0.0)
        setc("m_tfi_state_1to5y", has_n.values & (~ongoing_s) & (tfv > 365) & (tfv <= 1825), 0.0)
        tfi_bin_arr = np.full(len(ids), np.nan)
        cond_le = has_n.values & (~ongoing_s) & (tfv <= 365)
        cond_gt = has_n.values & (~ongoing_s) & (tfv > 365)
        tfi_bin_arr[cond_le] = 1.0
        tfi_bin_arr[cond_gt] = 0.0
        cols["m_tfi_lt1y_bin"] = tfi_bin_arr
        setc("m_tfi_state_gt5y", has_n.values & (~ongoing_s) & (tfv > 1825), 0.0)
        setc("m_no_prior_med0", (~has_n.values), 0.0)

        # Adjuvant / neoadjuvant (PTMEDSET 1,2 - official non-masked codes).
        adj = m0[m0.PTMEDSET.isin([1, 2])]
        adj_end = adj.PTMEDENDDAY
        adj_on = (adj_end.isna() | (adj_end >= 0)).groupby(adj[ID]).any()
        adj_maxend = adj[adj_end < 0].groupby(ID).PTMEDENDDAY.max()
        adj_ids = list(adj[ID].unique())
        pos_map = {pat: i for i, pat in enumerate(ids)}
        adj_gap_arr = np.full(len(ids), np.nan)
        for pat in adj_ids:
            i = pos_map.get(pat)
            if i is not None:
                if bool(adj_on.get(pat, False)):
                    adj_gap_arr[i] = 0.0
                else:
                    v = adj_maxend.get(pat, np.nan)
                    adj_gap_arr[i] = -float(v) if pd.notna(v) else np.nan
        adj_gap = pd.Series(adj_gap_arr, index=ids)
        setc("m_adj_n", adj.groupby(ID).size(), 0.0)
        setc("m_adj_ongoing", adj_on.astype(float), 0.0)
        setc("m_adj_gap_days", adj_gap)
        setc("m_adj_gap_le1y", (adj_gap <= 365).astype(float).where(adj_gap.notna()))

        # Prior treatment-free interval after setting 3 (advanced/other setting) - last start <= 0.
        mset3 = m0[m0.PTMEDSET == 3]
        setc("m_advset_last_end", -mset3.groupby(ID).PTMEDENDDAY.max())

        # Best tumor response (1 CR, 2 PR, 3 SD, 4 PD) and reason (1 progression, 2 non-progression).
        br = m0.PTMEDBRESP
        brn = br.notna().groupby(m0[ID]).sum()
        setc("m_bresp_known_n", brn, 0.0)
        for k in (1, 2, 3, 4):
            setc(f"m_bresp_c{k}", (br == k).groupby(m0[ID]).sum(), 0.0)
        setc("m_bresp_min", m0.groupby(ID).PTMEDBRESP.min())
        setc("m_bresp_max", m0.groupby(ID).PTMEDBRESP.max())
        setc("m_bresp_mean", m0.groupby(ID).PTMEDBRESP.mean())
        setc("m_any_cr", ((br == 1).groupby(m0[ID]).sum() > 0).astype(float), 0.0)
        setc("m_any_pd_best", ((br == 4).groupby(m0[ID]).sum() > 0).astype(float), 0.0)

        rs = m0.PTMEDREAS
        rn = rs.notna().groupby(m0[ID]).sum()
        rp = (rs == 1).groupby(m0[ID]).sum()
        setc("m_reason_known_n", rn, 0.0)
        setc("m_reas_prog_n", rp, 0.0)
        setc("m_reas_nonprog_n", (rs == 2).groupby(m0[ID]).sum(), 0.0)
        setc("m_reas_prog_frac", rp / rn.replace(0, np.nan))
        rp_le365 = ((rs == 1) & (end >= -365)).groupby(m0[ID]).sum()
        setc("m_reas_prog_end365", rp_le365, 0.0)
        rp_endneg = ((rs == 1) & (end < 0)).groupby(m0[ID]).sum()
        setc("m_reas_prog_before0", rp_endneg, 0.0)

    if len(rad):
        for k in range(1, 7):
            # Official non-masked RADIOLOC: 1 lymph nodes, 2 breast, 3 brain, 4 thorax, 5 abdomen, 6 other.
            setc(f"r_loc{k}", (rad.RADIOLOC == k).groupby(rad[ID]).sum(), 0.0)
        for k in (1, 2, 3):
            setc(f"r_set{k}", (rad.RADIOSET == k).groupby(rad[ID]).size(), 0.0)
        setc("r_n", rad.groupby(ID).size(), 0.0)
        setc("r_last_end_days", -rad.groupby(ID).RADIOENDDAY.max())
        setc("r_end_na_n", rad[rad.RADIOENDDAY.isna()].groupby(ID).size(), 0.0)
        setc("r_brain_any", ((rad.RADIOLOC == 3).groupby(rad[ID]).size() > 0).astype(float), 0.0)

    if len(sur):
        setc("s_n", sur.groupby(ID).size(), 0.0)
        for code in (0, 1, 98, 99):
            setc(f"s_resid{code}", (sur.SURGERYRESIDIS == code).groupby(sur[ID]).sum(), 0.0)
        setc("s_any_resid1", ((sur.SURGERYRESIDIS == 1).groupby(sur[ID]).size() > 0).astype(float), 0.0)
        setc("s_last_days", -sur.groupby(ID).SURGERYDAY.max())

    return pd.DataFrame(cols, index=pd.Index(ids, name=ID)).astype(float)


WIN_MEASURES = [
    ("ECOG", "ECOGDAY", "ECOG", lambda t: t.ECOG.clip(0, 4)),
    ("VS", "VSTESTDAY", "WEIGHT", lambda t: t.WEIGHT.clip(30, 200)),
    ("VS", "VSTESTDAY", "HRTRATE", lambda t: t.HRTRATE.clip(30, 180)),
    ("VS", "VSTESTDAY", "SYSBP", lambda t: t.SYSBP.clip(70, 230)),
    ("VS", "VSTESTDAY", "DIABP", lambda t: t.DIABP.clip(30, 140)),
    ("VS", "VSTESTDAY", "PULSE", lambda t: (t.SYSBP - t.DIABP).clip(10, 120)),
    ("VS", "VSTESTDAY", "BMI", lambda t: (t.WEIGHT / ((t.HEIGHT.where(t.HEIGHT.between(130, 210))) / 100.0) ** 2).clip(12, 60)),
    ("ECG", "ECGDAY", "QTCF", lambda t: t.QTCFTIME.clip(300, 650)),
    ("ECG", "ECGDAY", "QT", lambda t: t.QTINTERV.clip(220, 550)),
    ("ECG", "ECGDAY", "RR", lambda t: t.RRINTERV.clip(300, 1600)),
    ("ECG", "ECGDAY", "HR", lambda t: t.EGHEARTRAT.clip(30, 180)),
    ("QS1", "QSDAY", "S1", lambda t: t.SCORE1.clip(0, 100)),
    ("QS1", "QSDAY", "S2", lambda t: t.SCORE2.clip(0, 100)),
    ("QS1", "QSDAY", "S3", lambda t: t.SCORE3.clip(0, 100)),
    ("QS2", "QSDAY", "S4", lambda t: t.SCORE4.clip(0, 100)),
    ("QS2", "QSDAY", "S5", lambda t: t.SCORE5.clip(0, 100)),
]


def win_feats(tabs, ids, windows=((-30, 14), (14, 56), (56, 99)), names=("w1", "w2", "w3")):
    cols = {}
    for tname, daycol, vname, fn in WIN_MEASURES:
        t = tabs.get(tname, pd.DataFrame())
        if t.empty:
            continue
        d = t[[ID, daycol]].copy()
        d["val"] = fn(t).values
        d = d[[ID, daycol, "val"]].dropna()
        for (lo, hi), wn in zip(windows, names):
            sub = d[d[daycol].between(lo, hi)]
            cols[f"win_{vname}_{wn}"] = sub.groupby(ID).val.median().reindex(ids).values
    F = pd.DataFrame(cols, index=pd.Index(ids, name=ID)).astype(float)
    for vname in ("ECOG", "WEIGHT", "HRTRATE", "SYSBP", "PULSE", "BMI", "QTCF", "QT", "S1", "S2", "S3"):
        if f"win_{vname}_{names[0]}" in F and f"win_{vname}_{names[-1]}" in F:
            F[f"win_{vname}_chg"] = F[f"win_{vname}_{names[-1]}"] - F[f"win_{vname}_{names[0]}"]
    return F.astype(float)


def lm_window_table(tabs, ids):
    """Two fixed windows (-45,14) and (56,99), scaled [0,1] illness-oriented scores (<= 45 cols)."""
    A = pd.DataFrame(index=pd.Index(ids, name=ID))
    ws = ((-45, 14), (56, 99))

    def win_vals(t, daycol, val_s, prefix):
        d = pd.DataFrame({ID: t[ID].values, "day": t[daycol].values, "v": val_s.values}).dropna()
        out = {}
        for w, tag in zip(ws, ("b", "l")):
            out[f"{prefix}_{tag}"] = d[d.day.between(*w)].groupby(ID).v.median().reindex(ids).values
        out[f"{prefix}_c"] = out[f"{prefix}_l"] - out[f"{prefix}_b"]
        return out

    for col, tag, scale, zero in (
        ("ECOG", "ECOG", 0.25, 0.0),
        ("SCORE1", "S1", -0.01, 1.0),
        ("SCORE2", "S2", -0.01, 1.0),
        ("SCORE3", "S3", 0.01, 0.0),
        ("SCORE4", "S4", 0.01, 0.0),
        ("SCORE5", "S5", -0.01, 1.0),
    ):
        tn = "ECOG" if tag == "ECOG" else ("QS1" if tag in ("S1", "S2", "S3") else "QS2")
        dc = "ECOGDAY" if tn == "ECOG" else "QSDAY"
        t = tabs.get(tn, pd.DataFrame())
        if t.empty or col not in t:
            continue
        s = (t[col] * scale + zero).clip(0, 1)
        for k, v in win_vals(t, dc, s, f"lm_{tag}").items():
            A[k] = v
    ec = [c for c in A if c.startswith("lm_ECOG_")]
    qs = [f"lm_{x}" for x in ("S1", "S2", "S3", "S4", "S5") if any(c.startswith(f"lm_{x}_") for c in A)]
    for k, tag in (("b", "b"), ("l", "l"), ("c", "c")):
        ec_cols = [f"lm_ECOG_{k}"]
        if any(c in A for c in ec_cols):
            A[f"lm_unwell_{tag}"] = (A[f"lm_ECOG_{k}"] > 0).astype(float).where(A[f"lm_ECOG_{k}"].notna())
        qs_cols = [f"lm_{x}_{k}" for x in ("S1", "S2", "S3", "S4", "S5") if f"lm_{x}_{k}" in A]
        if qs_cols:
            A[f"lm_burden_{tag}"] = A[qs_cols].mean(axis=1)

    vs = tabs.get("VS", pd.DataFrame())
    if not vs.empty:
        for nm, val in (
            ("W", vs.WEIGHT.clip(30, 200)),
            ("HR", vs.HRTRATE.clip(30, 180)),
            ("BP", vs.SYSBP.clip(70, 230)),
            ("PULSE", (vs.SYSBP - vs.DIABP).clip(10, 120)),
            ("R2P", (vs.HRTRATE / vs.SYSBP.replace(0, np.nan)).clip(0.2, 2.0)),
        ):
            for k, v in win_vals(vs, "VSTESTDAY", val, f"lm_vs{nm}").items():
                A[k] = v
    return A.astype(float).replace([np.inf, -np.inf], np.nan)


def traj_block(tabs, ids):
    """Classic 9-stat trajectory summaries (like V13 CORE's v_/e_/g_/q_ block, without QRS/PR)."""
    cols = {}
    t_vs = tabs.get("VS", pd.DataFrame())
    tabs_local = dict(tabs)
    if not t_vs.empty:
        h = t_vs.HEIGHT.where(t_vs.HEIGHT.between(130, 210))
        h_med = h.groupby(t_vs[ID]).median()
        bmi = t_vs.WEIGHT / (t_vs[ID].map(h_med) / 100.0) ** 2
        t_vs = t_vs.assign(BMI=bmi.clip(12, 60), WEIGHT=t_vs.WEIGHT.astype(float))
        tabs_local["VS"] = t_vs
    t_ecg = tabs_local.get("ECG", pd.DataFrame())
    if not t_ecg.empty:
        tabs_local["ECG"] = t_ecg.assign(
            QTCFTIME=t_ecg.QTCFTIME.clip(300, 650),
            QTINTERV=t_ecg.QTINTERV.clip(220, 550),
            RRINTERV=t_ecg.RRINTERV.clip(300, 1600),
            EGHEARTRAT=t_ecg.EGHEARTRAT.clip(30, 180),
        )
    prefixes = {"VS": "v_", "ECOG": "e_", "ECG": "g_", "QS1": "q1_", "QS2": "q2_"}
    for name, (pref, day, vals) in VISIT_TABLES.items():
        t = tabs_local.get(name, pd.DataFrame())
        if t.empty:
            continue
        for v in vals.split():
            if v not in t:
                continue
            d = t[[ID, day, v]].dropna().sort_values([ID, day])
            if d.empty:
                continue
            x, y = d[day].astype(float), d[v].astype(float)
            by = d.groupby(ID)[v]
            n = (x * 0 + 1).groupby(d[ID]).sum()
            sx = x.groupby(d[ID]).sum()
            sy = y.groupby(d[ID]).sum()
            sxx = (x * x).groupby(d[ID]).sum()
            sxy = (x * y).groupby(d[ID]).sum()
            spread = n * sxx - sx ** 2
            out = by.agg(["first", "last", "min", "max", "mean"])
            out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
            dist = d[day].abs() + 1000 * (d[day] > 0)
            near = d.assign(distance=dist)[d[day] <= 14].sort_values([ID, "distance"], kind="stable")
            out["base"] = near.groupby(ID)[v].first()
            out["late"] = d[d[day] >= 56].groupby(ID)[v].last()
            out["dlate"] = out.late - out.base
            out = out.add_prefix(f"{pref}{v}_").reindex(ids)
            for c in out.columns:
                cols[c] = out[c].values
    return pd.DataFrame(cols, index=pd.Index(ids, name=ID)).astype(float)


def sched_block(tabs, ids):
    cols = {}
    for name in VISIT_TABLES:
        t = tabs.get(name, pd.DataFrame())
        if t.empty:
            cols[f"n_{name}"] = np.zeros(len(ids))
            cols[f"nd_{name}"] = np.zeros(len(ids))
            cols[f"lastd_{name}"] = np.full(len(ids), np.nan)
            continue
        day_col = VISIT_TABLES[name][1]
        g = t[[ID, day_col]].dropna().groupby(ID)[day_col]
        cols[f"n_{name}"] = t.groupby(ID).size().reindex(ids, fill_value=0).astype(float).values
        cols[f"nd_{name}"] = g.nunique().reindex(ids, fill_value=0).astype(float).values
        cols[f"lastd_{name}"] = g.max().reindex(ids).astype(float).values
    return pd.DataFrame(cols, index=pd.Index(ids, name=ID))




# ==============================================================================
# Core linear models
# ==============================================================================
class Scaler:
    def __init__(self, X):
        X = X.astype(float)
        self.med = X.median().fillna(0.0)
        Z = X.fillna(self.med)
        self.mu = Z.mean()
        self.sd = Z.std().replace(0.0, 1.0).fillna(1.0)

    def transform(self, X):
        Z = (X.fillna(self.med) - self.mu) / self.sd
        return Z.clip(-6.0, 6.0).values


class CoxRidgeM:
    def __init__(self, l2=0.05, by_opponents=False):
        self.l2 = l2
        self.opp = by_opponents

    def fit(self, X, T, E):
        from scipy.optimize import minimize

        self.cols = list(X.columns)
        self.scale = Scaler(X)
        o = np.argsort(-T, kind="stable")
        Z, t = self.scale.transform(X)[o], np.asarray(T, float)[o]
        e = np.asarray(E, float)[o]
        n = len(t)
        end = np.searchsorted(-t, -t, "right") - 1
        if self.opp:
            later = np.searchsorted(-t, -t, "left")
            same = pd.Series(1 - e).groupby(t).transform("sum").values
            e = e * (later + same)
        e = e / max(e.sum(), 1.0)

        def loss(beta):
            eta = Z @ beta
            eta = eta - eta.max()
            w = np.exp(eta)
            at_risk = np.cumsum(w)[end]
            pull = np.cumsum(np.bincount(end, e / np.maximum(at_risk, 1e-20), n)[::-1])[::-1]
            val = e @ (np.log(np.maximum(at_risk, 1e-20)) - eta) + 0.5 * self.l2 * (beta @ beta)
            grad = Z.T @ (w * pull - e) + self.l2 * beta
            return val, grad

        self.beta = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}
        ).x
        return self

    def predict(self, X):
        return self.scale.transform(X[self.cols]) @ self.beta


class XGBModel:
    def __init__(self, kind="cox", depth=2, rounds=300, seed=11):
        self.kind, self.depth, self.rounds, self.seed = kind, depth, rounds, seed

    def fit(self, X, T, E):
        import xgboost as xgb

        self.cols = list(X.columns)
        Xv = X.values.astype(np.float32)
        nthr = THREADS
        if self.kind == "cox":
            d = xgb.DMatrix(Xv)
            d.set_label(np.where(E == 1, T, -T).astype(np.float32))
            params = dict(
                objective="survival:cox", eta=0.03, max_depth=self.depth, subsample=0.85,
                colsample_bynode=0.65, min_child_weight=8, reg_lambda=8.0, nthread=nthr,
                verbosity=0, seed=self.seed,
            )
            self.m = xgb.train(params, d, self.rounds)
        else:
            t = np.maximum(T - 99.0, 1.0).astype(np.float64)
            d = xgb.DMatrix(Xv)
            d.set_float_info("label_lower_bound", t)
            d.set_float_info("label_upper_bound", np.where(E == 1, t, np.inf))
            params = dict(
                objective="survival:aft", eval_metric="aft-nloglik",
                aft_loss_distribution="normal", aft_loss_distribution_scale=1.0,
                eta=0.03, max_depth=self.depth, subsample=0.85, colsample_bynode=0.65,
                min_child_weight=10, reg_lambda=5.0, nthread=nthr, verbosity=0, seed=self.seed,
            )
            self.m = xgb.train(params, d, self.rounds)
        return self

    def predict(self, X):
        import xgboost as xgb

        p = self.m.predict(xgb.DMatrix(X[self.cols].values.astype(np.float32)), output_margin=True)
        return p if self.kind == "cox" else -p


class CatCoxM:
    def __init__(self, depth=3, seed=13):
        self.depth, self.seed = depth, seed

    def fit(self, X, T, E):
        from catboost import CatBoostRegressor

        self.cols = list(X.columns)
        self.m = CatBoostRegressor(
            loss_function="Cox", iterations=300, depth=self.depth, learning_rate=0.035,
            l2_leaf_reg=12, random_seed=self.seed, thread_count=THREADS, verbose=False,
            allow_writing_files=False,
        ).fit(X[self.cols].values.astype(float), np.where(E == 1, T - 99.0, -(T - 99.0)))
        return self

    def predict(self, X):
        return self.m.predict(X[self.cols].values.astype(float))


def thin_longitudinal(tabs, days=(-14, 14, 42, 70, 98), window=8):
    """Simulate protocol-scheduled visits (every ~28 days plus a baseline visit)."""
    out = {k: v.copy() for k, v in tabs.items()}
    daycols = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
    for name in VISIT_TABLES:
        t = tabs.get(name, pd.DataFrame())
        if t.empty or name not in daycols:
            out[name] = t.copy()
            continue
        dc = daycols[name]
        pieces = []
        # For each patient and target slot keep closest available record within the slot.
        target_windows = [(-21, 7), (14, 42), (42, 70), (70, 99)]
        for a, b in target_windows:
            sub = t[t[dc].between(a, b)].copy()
            if sub.empty:
                continue
            mid = 0.5 * (a + b)
            sub["_dist"] = (sub[dc] - mid).abs()
            sub = sub.sort_values([ID, "_dist", dc], kind="stable").drop_duplicates(ID, keep="first")
            pieces.append(sub.drop(columns=["_dist"]))
        out[name] = pd.concat(pieces, ignore_index=True) if pieces else t.iloc[0:0].copy()
    return out


def keep_patients(base, tabs, mask):
    keep_ids = set(base.loc[mask, ID].values)
    b2 = base.loc[mask].reset_index(drop=True)
    t2 = {k: (v[v[ID].isin(keep_ids)].reset_index(drop=True) if len(v) else v.copy()) for k, v in tabs.items()}
    return b2, t2


# ==============================================================================
# Dataset profile (aggregate only)
# ==============================================================================
def vc_map(s):
    out = {}
    for k, v in s.value_counts(dropna=False).items():
        key = str(int(k)) if (k is not None and pd.notna(k)) else "NaN"
        out[key] = int(v)
    return out


def profile_data(base, tabs):
    T = base.PROGRESSDAY.values.astype(float)
    E = base.PROGRESS.values.astype(int)
    q = lambda arr: [round(float(np.quantile(arr, x)), 2) for x in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)]
    prof = {
        "n_train": int(len(base)),
        "event_mean": round(float(E.mean()), 4),
        "T_all_q": q(T),
        "T_event_q": q(T[E == 1]),
        "T_cens_q": q(T[E == 0]) if (E == 0).any() else [],
        "frac_T_le": {str(h): round(float((T <= h).mean()), 4) for h in (180, 249, 365, 548, 730, 1000, 1500)},
        "frac_ev_T_le": {
            str(h): round(float(((T <= h) & (E == 1)).sum() / max(E.sum(), 1)), 4)
            for h in (180, 249, 365, 548, 730, 1000)
        },
    }
    # Modulo 56 check (weekly/8-week scan rhythm)
    rem56 = np.mod(T[E == 1], 56).astype(int)
    hist56, _ = np.histogram(rem56, bins=np.linspace(0, 56, 15))
    prof["ev_T_mod56_14bins"] = [int(x) for x in hist56]

    zero_cols = [c for c in base.columns if base[c].isna().all() or (base[c].fillna(0) == 0).all()]
    prof["zero_train_cols"] = sorted([str(c) for c in zero_cols])
    prof["zero_train_count"] = len(zero_cols)
    # Group zero cols by letter prefix only (helps interpret what the 60 aliases are)
    from collections import Counter

    pref_cnt = Counter("".join(ch for ch in c if not ch.isdigit()).rstrip("_") for c in prof["zero_train_cols"])
    prof["zero_cols_prefix_counts"] = dict(pref_cnt.most_common(30))

    for c in ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "MENOSTAT", "STAGEINIT"):
        if c in base:
            prof[f"mean_{c}"] = round(float(pd.to_numeric(base[c], errors="coerce").mean()), 4)
    prof["frac_premeno1"] = round(float((base.MENOSTAT == 1).mean()), 4)
    prof["frac_stageinit8"] = round(float((base.STAGEINIT == 8).mean()), 4)
    prof["frac_hg3"] = round(float((base.HISTGRAD == 3).mean()), 4)
    prof["totals_medians"] = {c: float(base[c].median()) for c in TOTALS if c in base}

    # Mask sizes (non-masked codes only)
    med = tabs["PriorMED"]
    m0 = med[med.PTMEDSTARTDAY <= 0]
    set3_cnt = m0[m0.PTMEDSET == 3].groupby(ID).size()
    s3 = base[ID].map(set3_cnt).fillna(0).values
    et_mask = base.THERAPY4.values != 1
    # ECOG mean up to day 99 per patient
    ec = tabs["ECOG"]
    ec_mean = base[ID].map(ec.groupby(ID).ECOG.mean()) if len(ec) else pd.Series(np.nan, index=base.index)
    prof["n_no_ther4"] = int(et_mask.sum())
    prof["frac_ther4_one"] = round(float((base.THERAPY4 == 1).mean()), 4)
    prof["frac_prior_set3_gt0"] = round(float((s3 > 0).mean()), 4)
    prof["frac_prior_set3_gt1"] = round(float((s3 > 1).mean()), 4)
    tl_mask = et_mask & (s3 <= 1) & ((ec_mean.values <= 1.0) | np.isnan(ec_mean.values))
    tl_mask_strict = et_mask & (s3 <= 1) & (ec_mean.values <= 1.0)
    prof["n_tl_mask"] = int(tl_mask.sum())
    prof["n_tl_mask_strict_ecog"] = int(tl_mask_strict.sum())
    prof["_masks"] = {"et": et_mask, "tl": tl_mask, "tl_strict": tl_mask_strict}

    if len(med):
        end_na = med.PTMEDENDDAY.isna()
        prof["PriorMED"] = {
            "rows": int(len(med)),
            "frac_start_le0": round(float((med.PTMEDSTARTDAY <= 0).mean()), 4),
            "frac_start_gt0": round(float((med.PTMEDSTARTDAY > 0).mean()), 4),
            "patients_with_start_gt0": int(med[med.PTMEDSTARTDAY > 0][ID].nunique()),
            "frac_end_na": round(float(end_na.mean()), 4),
            "bresp_na_given_end_na": round(float(med.PTMEDBRESP[end_na].isna().mean()), 4),
            "reas_na_given_end_na": round(float(med.PTMEDREAS[end_na].isna().mean()), 4),
            "bresp_na_given_end_known": round(float(med.PTMEDBRESP[~end_na].isna().mean()), 4),
            "end_max_when_notna": float(med.PTMEDENDDAY.max()) if med.PTMEDENDDAY.notna().any() else None,
            "start_min": float(med.PTMEDSTARTDAY.min()) if med.PTMEDSTARTDAY.notna().any() else None,
            "ptmedset_row_counts": vc_map(med.PTMEDSET),
            "bresp_row_counts": vc_map(med.PTMEDBRESP),
        }
    if len(tabs["PriorRAD"]):
        rad = tabs["PriorRAD"]
        prof["PriorRAD"] = {
            "rows": int(len(rad)),
            "r_loc_counts": vc_map(rad.RADIOLOC),
            "r_end_na_frac": round(float(rad.RADIOENDDAY.isna().mean()), 4),
            "r_end_max": float(rad.RADIOENDDAY.max()) if rad.RADIOENDDAY.notna().any() else None,
        }
    if len(tabs["PriorSUR"]):
        sur = tabs["PriorSUR"]
        prof["PriorSUR"] = {
            "rows": int(len(sur)),
            "resid_counts": vc_map(sur.SURGERYRESIDIS),
        }
    prof["visit_patients_and_median_rows"] = {
        k: {
            "patients": int(v[ID].nunique()) if len(v) else 0,
            "median_rows_per_pt": float(v.groupby(ID).size().median()) if len(v) else 0.0,
        }
        for k, v in tabs.items()
    }
    return prof


# ==============================================================================
# SurvivalPFN evaluation (5-fold context 512, budget-guarded, on V_lm view)
# ==============================================================================
# ==============================================================================
# Clean feature views (aligned on ID; callers use .iloc positional indexing)
# ==============================================================================
def usable_for_train(Xtr, min_diff=10):
    """Columns varying in >=min_diff rows relative to their mode inside Xtr (never look at val/test)."""
    cols = []
    for c in Xtr.columns:
        s = Xtr[c].values.astype(float)
        filled = np.where(np.isnan(s), -987654321.0, np.round(s, 6))
        _, cnt = np.unique(filled, return_counts=True)
        if len(cnt) and len(s) - int(cnt.max()) >= min_diff:
            cols.append(c)
    return cols


def lm_prov_landmark_extra(base):
    """Extra patient-level features for the fixed-window landmark view (numbered site flags only)."""
    b = base.set_index(ID)
    grade = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))
    dx_days = (-b.STAGEINITDAY).clip(lower=0).astype(float)
    out = pd.DataFrame(index=b.index)
    out["age_grp"] = b.AGEGROUP.astype(float)
    out["age_old"] = (b.AGEGROUP >= 4).astype(float).where(b.AGEGROUP.notna())
    out["meno_post"] = (b.MENOSTAT == 2).astype(float).where(b.MENOSTAT.notna())
    out["p_meta"] = b.META.astype(float)
    out["p_loc"] = b.LOC.astype(float)
    out["stage_init"] = b.STAGEINIT.astype(float)
    out["stage_bsl"] = b.STAGEBSL.astype(float)
    out["stage_denovo8"] = (b.STAGEINIT == 8).astype(float).where(b.STAGEINIT.notna())
    out["st_ge5"] = (b.STAGEINIT >= 5).astype(float).where(b.STAGEINIT.notna())
    out["p_grade"] = grade.astype(float)
    out["grade_hi"] = (grade >= 3).astype(float).where(grade.notna())
    for k in range(1, 7):
        out[f"met_site_{k}"] = b[f"METALOC{k}"].astype(float)
    for k in range(1, 4):
        out[f"rec_st_{k}"] = b[f"RECSTATUS{k}"].astype(float)
    for k in range(1, 5):
        out[f"base_ther_{k}"] = b[f"THERAPY{k}"].astype(float)
    out["et_sum"] = b[["THERAPY1", "THERAPY2", "THERAPY3"]].sum(axis=1, min_count=1).astype(float)
    out["log_dx_y"] = np.log1p(dx_days / 365.25)
    return out.astype(float)


def build_views(base, tabs):
    ids = list(base[ID].values)
    idx = pd.Index(ids, name=ID)
    P = patient_clean(base).reindex(index=idx)
    PC = prior_clean(tabs, ids).reindex(index=idx)
    W = win_feats(tabs, ids).reindex(index=idx)
    T = traj_block(tabs, ids).reindex(index=idx)
    S = sched_block(tabs, ids).reindex(index=idx)
    tot = base.set_index(ID)[TOTALS].reindex(index=idx).astype(float)
    mh = tot[["MHCOUNT"]].copy()
    LMW = lm_window_table(tabs, ids).reindex(index=idx)
    LP = lm_prov_landmark_extra(base).reindex(index=idx)

    # Pure baseline patient features ONLY (no visits, no prior therapy history, no totals).
    V_base_pt = P.copy()

    # Baseline patient + prior therapy history (before/at Day 0) + medical history count; zero visit tables.
    V_base_prior = pd.concat([P, PC, mh], axis=1)

    # Same + visit schedule counts (tests pure schedule-intensity signal).
    V_base_prior_sched = pd.concat([P, PC, mh, S], axis=1)

    # Clinical-only view: patient + prior history + ECOG stats + MHCOUNT (no BP/HR/ECG vitals, no visit counts).
    ecog_cols = [c for c in T.columns if c.startswith("e_ECOG_")]
    # Keep clean ECOG summary columns (exclude visit-count-like columns if any; traj_block has 9 stats per measure).
    V_clin = pd.concat([P, PC, T[ecog_cols], mh], axis=1)

    views = {
        "V_base_pt": V_base_pt,
        "V_base_prior": V_base_prior,
        "V_clin": V_clin,
        "V_traj_tot": pd.concat([P, PC, T, tot], axis=1),
        "V_win_tot": pd.concat([P, PC, W, tot], axis=1),
        "V_win": pd.concat([P, PC, W], axis=1),
        "V_win_mh": pd.concat([P, PC, W, mh], axis=1),
        "V_base_prior_sched": V_base_prior_sched,
    }
    # SurvivalPFN landmark view: fixed two windows (-45..14, 56..99) illness-scaled scores + landmark baseline
    # (mirrors Provorov's design so visit frequency differences matter less; <95 columns -> no internal SVD).
    PC_lm_cols = [
        c for c in (
            "m_n0", "m_has0", "m_nclass0", "m_set1", "m_set2", "m_set3",
            "m_anyset1", "m_anyset3", "m_ongoing0", "m_tfi_fade365", "m_tfi_lt1y_bin",
            "m_no_prior_med0", "m_bresp_c4", "m_bresp_min", "m_bresp_max", "m_any_pd_best", "m_reas_prog_n",
            "m_reas_prog_frac", "m_reas_prog_before0", "r_n", "r_set3",
            "s_n", "s_any_resid1",
        ) if c in PC.columns
    ]
    V_lm = pd.concat(
        [LP, PC[PC_lm_cols], LMW], axis=1
    ).reindex(index=idx).astype(float)
    views["V_lm"] = V_lm

    clean = {}
    for name, df in views.items():
        df = df.loc[:, ~df.columns.duplicated()]
        df = df.astype(float).replace([np.inf, -np.inf], np.nan)
        clean[name] = df
    return clean


# ==============================================================================
# Subsets of train (ST2 registry) used as proxies / stress groups (official codes only)
# ==============================================================================
def build_masks(base, tabs):
    n = len(base)
    ids = list(base[ID].values)
    th = base.set_index(ID)[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].reindex(ids)
    et_cnt = th[["THERAPY1", "THERAPY2", "THERAPY3"]].sum(axis=1, min_count=1)
    has_et_partner = (et_cnt >= 1).values
    no_chemo = (th.THERAPY4 != 1).values
    et_only = has_et_partner & no_chemo

    med = tabs["PriorMED"]
    m0 = med[med.PTMEDSTARTDAY <= 0] if len(med) else med
    set3_n = m0[m0.PTMEDSET == 3].groupby(ID).size().reindex(ids, fill_value=0).values if len(m0) else np.zeros(n, int)
    s3_0 = set3_n == 0
    s3_le1 = set3_n <= 1

    # Trial-like ST2 proxy (proven literature: last ECOG <= 1 & >=3 distinct ECOG assessment days by Day 99).
    ec = tabs["ECOG"]
    ec_ok = ec[ec.ECOGDAY <= 99].dropna(subset=["ECOGDAY", "ECOG"]) if len(ec) else ec
    ec_cnt = ec_ok.groupby(ID).ECOGDAY.nunique().reindex(ids, fill_value=0).values if len(ec_ok) else np.zeros(n, int)
    if len(ec_ok):
        last_ecog = (
            ec_ok.sort_values([ID, "ECOGDAY"])
            .groupby(ID)
            .ECOG.last()
            .reindex(ids)
            .values
        )
    else:
        last_ecog = np.full(n, np.nan)
    tl_ecog = (ec_cnt >= 3) & (last_ecog <= 1.0)

    # Also ECOG >=3 days by Day 99 regardless of last score (visit protocol density proxy).
    ecog_dense = ec_cnt >= 3

    masks = {
        "no_chemo": np.asarray(no_chemo, bool),
        "et_only": np.asarray(et_only, bool),
        "s3_zero": np.asarray(et_only & s3_0, bool),        # baseline ET partner, no chemo, 0 prior PTMEDSET=3 regimens
        "s3_le1": np.asarray(et_only & s3_le1, bool),       # baseline ET partner, no chemo, <=1 prior PTMEDSET=3 regimens
        "tl_ecog": np.asarray(tl_ecog, bool),               # >=3 ECOG days & last ECOG <=1 by Day 99
        "ecog_dense": np.asarray(ecog_dense, bool),         # >=3 distinct ECOG days by Day 99
        "tl_ecog_s3": np.asarray(tl_ecog & no_chemo & s3_le1, bool),
    }
    # Complements to show within-ST2 contrast directly (e.g. C on group vs C on the rest).
    masks["not_tl_ecog"] = np.asarray(~tl_ecog, bool)
    masks["not_s3_le1"] = np.asarray(~(et_only & s3_le1), bool)
    return masks


# ==============================================================================
# Additional models (all return risk: higher = earlier progression)
# ==============================================================================
# Literature-supported log(HR) directions/magnitudes on DOCUMENTED unmasked variables ONLY:
# - p_grade (HISTGRAD 1..4): higher grade worse -> logHR ~0.30 per grade (data.md: 1 well ... 4 undifferentiated).
# - p_nsites: count of positive flags among numbered METALOC1..6 (site burden count, no site identity assumed).
# - m_tfi_lt1y_bin: last ended prior regimen before Day 0 ended <=365d before Day 0 (1) vs >365d (0) (TFI short vs long).
# - m_any_pd_best: any prior regimen best response PTMEDBRESP==4 (official code = Progressive Disease).
# - m_reas_prog_before0: count of prior stops PTMEDREAS==1 (official code = progression-induced) ended before Day 0.
# - win_ECOG_w1: ECOG grade 0..4 median in days (-30,14) (official ECOG 0 fully active ... 4 disabled).
PRIOR_BETA_RAW = {
    "p_grade": 0.30,
    "p_nsites": 0.15,
    "m_tfi_lt1y_bin": 0.60,
    "m_any_pd_best": 0.50,
    "m_reas_prog_before0": 0.20,
    "win_ECOG_w1": 0.22,
}


class CoxPriorM:
    """Cox ridge where selected documented clinical features are shrunk toward prior beta0 rather than 0."""

    def __init__(self, l2=0.15, prior_l2=2.0):
        self.l2 = l2
        self.prior_l2 = prior_l2

    def fit(self, X, T, E):
        from scipy.optimize import minimize

        self.cols = list(X.columns)
        self.scale = Scaler(X)
        Zall = self.scale.transform(X)
        sd_arr = np.asarray(self.scale.sd.values, float)
        beta0 = np.zeros(len(self.cols))
        reg_w = np.full(len(self.cols), self.l2)
        for j, c in enumerate(self.cols):
            if c in PRIOR_BETA_RAW:
                beta0[j] = PRIOR_BETA_RAW[c] * float(sd_arr[j])
                reg_w[j] = self.prior_l2
        self.beta0 = beta0
        self.reg_w = reg_w
        o = np.argsort(-np.asarray(T, float), kind="stable")
        Z = Zall[o]
        t = np.asarray(T, float)[o]
        e_raw = np.asarray(E, float)[o]
        n = len(t)
        end = np.searchsorted(-t, -t, "right") - 1
        e_mass = e_raw / max(e_raw.sum(), 1.0)

        def loss(beta):
            eta = Z @ beta
            eta = eta - eta.max()
            w = np.exp(eta)
            at_risk = np.maximum(np.cumsum(w)[end], 1e-20)
            pull = np.cumsum(np.bincount(end, e_mass / at_risk, n)[::-1])[::-1]
            diff = beta - beta0
            val = float(e_mass @ (np.log(at_risk) - eta)) + 0.5 * float(np.sum(reg_w * diff * diff))
            grad = Z.T @ (w * pull - e_mass) + reg_w * diff
            return val, grad

        self.beta = minimize(
            loss, beta0.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 400}
        ).x
        return self

    def predict(self, X):
        return self.scale.transform(X[self.cols]) @ self.beta


class PairsLogitM:
    """Balanced pairwise logistic loss (directly targets concordant ordering, V13 LinePairs / ProbitCox style)."""

    def __init__(self, l2=0.3, balance=True):
        self.l2 = l2
        self.balance = balance

    def fit(self, X, T, E):
        from scipy.optimize import minimize

        self.cols = list(X.columns)
        self.scale = Scaler(X)
        Z = self.scale.transform(X)
        pe = PairEngine(T, E)
        i, j = pe.i, pe.j
        n = len(T)
        if self.balance and len(i) > 0:
            cnt = np.bincount(np.r_[i, j], minlength=n).astype(float)
            w = 1.0 / np.sqrt(np.maximum(cnt[i], 1.0) * np.maximum(cnt[j], 1.0))
        else:
            w = np.ones(len(i), float)
        w = w / max(w.sum(), 1e-12)
        l2 = self.l2

        from scipy.special import expit

        def loss(beta):
            s = Z @ beta
            d = s[i] - s[j]  # i progressed before j (Ti<Tj or tie censored) -> want s[i] > s[j]
            dj = -d
            val = float(w @ np.logaddexp(0.0, dj) + 0.5 * l2 * (beta @ beta))
            # u = s[j]-s[i], loss=softplus(u): dL/ds[i]=-w*sigmoid(u), dL/ds[j]=+w*sigmoid(u)
            gu = w * expit(dj)
            grad = Z.T @ (np.bincount(j, gu, minlength=n) - np.bincount(i, gu, minlength=n)) + l2 * beta
            return val, grad

        self.beta = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}
        ).x
        return self

    def predict(self, X):
        return self.scale.transform(X[self.cols]) @ self.beta


class CatAftM:
    """CatBoost SurvivalAft (Normal scale 0.75, depth 2) on T-99; risk = -predicted log-time."""

    def __init__(self, seed=17, iters=300, scale=0.75):
        self.seed, self.iters, self.scale = seed, iters, scale

    def fit(self, X, T, E):
        from catboost import CatBoostRegressor

        self.cols = list(X.columns)
        t = np.maximum(np.asarray(T, float) - 99.0, 1.0)
        e = np.asarray(E, int)
        label = np.column_stack([t, np.where(e == 1, t, -1.0)]).astype(float)
        self.m = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist=Normal;scale={self.scale}",
            iterations=self.iters, depth=2, learning_rate=0.03, l2_leaf_reg=20.0,
            rsm=0.5, random_seed=self.seed, thread_count=min(4, CPU_COUNT),
            verbose=False, allow_writing_files=False,
        )
        self.m.fit(X[self.cols].values.astype(float), label)
        return self

    def predict(self, X):
        return -self.m.predict(X[self.cols].values.astype(float))


MODEL_SPECS = {
    "cox15": lambda: CoxRidgeM(l2=0.15),
    "cox_opp25": lambda: CoxRidgeM(l2=0.25, by_opponents=True),
    "cox_prior_firm": lambda: CoxPriorM(l2=0.15, prior_l2=2.0),
    "cox_prior_soft": lambda: CoxPriorM(l2=0.15, prior_l2=0.5),
    "pairs03": lambda: PairsLogitM(l2=0.3, balance=True),
    "pairs15": lambda: PairsLogitM(l2=1.5, balance=True),
    "xgb_aft_d1": lambda: XGBModel(kind="aft", depth=1, rounds=350),
    "xgb_aft_d2": lambda: XGBModel(kind="aft", depth=2, rounds=300),
    "xgb_cox_d2": lambda: XGBModel(kind="cox", depth=2, rounds=300),
    "cat_cox": lambda: CatCoxM(depth=3),
    "cat_aft": lambda: CatAftM(),
}


def build_cv_plan():
    plan = []
    main_views = [
        "V_base_pt", "V_base_prior", "V_clin", "V_traj_tot",
        "V_win_tot", "V_win", "V_win_mh", "V_lm",
    ]
    main_models = list(MODEL_SPECS.keys())
    for vk in main_views:
        for mk in main_models:
            plan.append((vk, mk))
    for mk in ("cox15", "cox_opp25", "pairs15", "xgb_aft_d2", "cat_aft"):
        plan.append(("V_base_prior_sched", mk))
    return list(dict.fromkeys(plan))


def fixed_prior_scores(views):
    """Label-free fixed risk scores (no fitting on outcomes at all!)."""
    out = {}
    try:
        F = views["V_traj_tot"]
        raw = {}
        for c in PRIOR_BETA_RAW:
            if c in F.columns:
                s = F[c].values.astype(float)
                med = float(np.nanmedian(s)) if np.isfinite(s).any() else 0.0
                raw[c] = np.where(np.isnan(s), med, s)
        s6 = sum(v * raw[c] for c, v in PRIOR_BETA_RAW.items() if c in raw)
        out["lit6_full"] = s6
        if all(c in raw for c in ("p_grade", "p_nsites", "win_ECOG_w1")):
            out["grade_sites_ecog3"] = 0.30 * raw["p_grade"] + 0.15 * raw["p_nsites"] + 0.22 * raw["win_ECOG_w1"]
        bp = views["V_base_pt"]
        g = bp["p_grade"].values.astype(float)
        ns = bp["p_nsites"].values.astype(float)
        g = np.where(np.isnan(g), np.nanmedian(g), g)
        ns = np.where(np.isnan(ns), np.nanmedian(ns), ns)
        out["base_grade_sites"] = 0.30 * g + 0.15 * ns
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


# ==============================================================================
# SurvivalPFN (Apache-2.0, zero-shot; dataset leoprovorov/survivalpfn-v01-offline)
# ==============================================================================
def run_survivalpfn(view_X, T, E, folds, masks, anchor_rep0, budget_s):
    info = {"status": "started", "view": "V_lm", "view_shape": list(view_X.shape)}
    t0 = time.time()

    def left():
        return (time.time() - t0) < budget_s

    try:
        if SELFTEST:
            info["status"] = "skipped_selftest"
            return info
        import hashlib
        import pathlib
        import torch

        torch.set_num_threads(max(2, min(4, CPU_COUNT)))
        torch.manual_seed(19)
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

        wpath = next(pathlib.Path("/kaggle/input").rglob("survivalpfn_v0.1.pt"))
        artifact = wpath.parent
        code_file = next(artifact.rglob("survival_estimator.py"), None)
        if code_file is None:
            code_file = next(pathlib.Path("/kaggle/input").rglob("survival_estimator.py"), None)
        if code_file is None:
            # Dataset may carry the package as survivalpfn-inference.zip -> extract to local temp (no internet needed).
            import tempfile
            import zipfile

            archive = artifact / "survivalpfn-inference.zip"
            if not archive.exists():
                archive = next(pathlib.Path("/kaggle/input").rglob("survivalpfn-inference.zip"), None)
            if archive is None or not archive.exists():
                raise FileNotFoundError("survival_estimator.py and survivalpfn-inference.zip not found in /kaggle/input")
            dest = pathlib.Path(tempfile.gettempdir()) / f"spfn_rt_{int(time.time())}"
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dest)
            code_file = next(dest.rglob("survival_estimator.py"))
        info["code_file_rel_depth"] = len(code_file.parts) - len(pathlib.Path("/kaggle/input").parts)
        # Package directory is the parent of survival_estimator.py named 'survivalpfn'; sys.path entry is its parent.
        pkg_dir = code_file.parent
        src_root = pkg_dir.parent if pkg_dir.name == "survivalpfn" else code_file.parent.parent
        sys.path.insert(0, str(src_root))
        from survivalpfn import SurvivalEstimator

        # Expected SHA-256 from public V13 notebook (only store boolean, never hashes in JSON).
        expected_sha = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
        try:
            info["checkpoint_sha_match_expected"] = bool(
                hashlib.sha256(wpath.read_bytes()).hexdigest() == expected_sha
            )
        except Exception:
            info["checkpoint_sha_match_expected"] = None

        # Load neural weights ONCE, reuse icl_model across contexts (fit() skips torch.load when model_path=None).
        t_load = time.time()
        loader_est = SurvivalEstimator(device="cpu", model_path=str(wpath))
        loader_est.load_model()
        shared_icl = loader_est.icl_model
        info["max_feature_size"] = int(getattr(loader_est, "max_feature_size", 99) or 99)
        del loader_est
        info["load_model_s"] = round(time.time() - t_load, 2)

        def new_est():
            try:
                return SurvivalEstimator(device="cpu", model_path=None, icl_model=shared_icl, calibrate=False)
            except Exception:
                return SurvivalEstimator(device="cpu", model_path=str(wpath), calibrate=False)

        # Non-constant columns on full train, capped at 95 (< max_feature_size=99 so no TruncatedSVD!).
        keep = [c for c in view_X.columns if view_X[c].nunique(dropna=False) > 1]
        max_k = min(95, max(1, info["max_feature_size"] - 4))
        keep = keep[:max_k]
        info["n_cols_used"] = len(keep)
        X_np = view_X[keep].values.astype(np.float32)  # NaNs handled natively via context maskmean -> 0

        rep0 = sorted({r for r, _, _ in folds})[0]
        rep_folds = [(tr, va) for r, tr, va in folds if r == rep0]
        info["n_rep0_folds"] = len(rep_folds)

        # Mode 1: full fold-train context (V13 style: all training patients in context).
        # Mode 2: context bagging (up to 5 contexts of <=512 patients each, mean of within-fold rank01).
        oof_full = np.full(len(T), np.nan)
        oof_bag = np.full(len(T), np.nan)
        bag_counts = np.zeros(len(T), int)
        forward_times = []
        full_fold_times = []
        bag_fold_times = []
        context_forward_times_s = forward_times

        for fi, (tr, va) in enumerate(rep_folds):
            if not left():
                info["stopped_early_budget"] = True
                break
            # --- full context ---
            t1 = time.time()
            try:
                est = new_est()
                est.fit(
                    X=X_np[tr],
                    T=(T[tr] - 99.0).astype(np.float32),
                    delta=E[tr].astype(np.float32),
                )
                dist = est.predict_event_distribution(X_np[va])
                sc_full = 0.5 * rank01(-dist.median().detach().cpu().numpy()) + 0.5 * rank01(
                    -dist.rmst().detach().cpu().numpy()
                )
                oof_full[va] = rank01(sc_full)
                dt_full = time.time() - t1
                full_fold_times.append(round(dt_full, 2))
            except Exception as ef:
                info[f"full_ctx_fold_{fi}_error"] = f"{type(ef).__name__}: {str(ef)[:160]}"

            # --- context bagging (5 sampled contexts of <=512 stratified rows from tr) ---
            if left():
                tb = time.time()
                done_bags = []
                ctx_list = []
                for b in range(5):
                    rng = np.random.default_rng(3100 + fi * 17 + b * 101)
                    if len(tr) <= 512:
                        sub = tr
                    else:
                        e_tr = E[tr]
                        c1 = tr[e_tr == 1]
                        c0 = tr[e_tr == 0]
                        n1 = min(len(c1), 256)
                        n0 = min(len(c0), 512 - n1)
                        sub = np.concatenate(
                            [rng.choice(c1, n1, replace=False), rng.choice(c0, n0, replace=False)]
                        )
                    ctx_list.append(sub)
                for b, ctx_idx in enumerate(ctx_list):
                    if not left():
                        break
                    tc_ctx = time.time()
                    try:
                        est = new_est()
                        est.fit(
                            X=X_np[ctx_idx],
                            T=(T[ctx_idx] - 99.0).astype(np.float32),
                            delta=E[ctx_idx].astype(np.float32),
                        )
                        dist = est.predict_event_distribution(X_np[va])
                        rk = 0.5 * rank01(-dist.median().detach().cpu().numpy()) + 0.5 * rank01(
                            -dist.rmst().detach().cpu().numpy()
                        )
                        done_bags.append(rank01(rk))
                        forward_times.append(round(time.time() - tc_ctx, 2))
                    except Exception as eb:
                        info.setdefault("bag_errors", []).append(f"fold{fi}_b{b}: {type(eb).__name__}: {str(eb)[:120]}")
                    # Check budget margin against typical context duration before next context.
                    if forward_times and (time.time() - t0) + 1.5 * forward_times[-1] > budget_s:
                        break
                bag_fold_times.append(round(time.time() - tb, 2))
                if done_bags:
                    oof_bag[va] = np.mean(done_bags, axis=0)
                    bag_counts[va] = len(done_bags)
            info[f"fold_{fi}_elapsed_total_s"] = round(time.time() - t0, 1)
            # Persist progress summary into RESULTS via caller after return? Simpler: return info and let main update.
            # Here store partial dict snapshot to RESULTS via global key for atomic save on each fold.
            RESULTS["survivalpfn_partial"] = summarize_pfn_arrays(oof_full, oof_bag, T, E, masks, anchor_rep0, bag_counts)
            save_results()

        info["full_fold_times_s"] = full_fold_times
        info["bag_fold_times_s"] = bag_fold_times
        info["ctx_forward_times_s"] = forward_times
        info["summary"] = summarize_pfn_arrays(oof_full, oof_bag, T, E, masks, anchor_rep0, bag_counts)
        info["status"] = "ok"
    except Exception as e:
        info["status"] = "error"
        info["error"] = f"{type(e).__name__}: {str(e)[:240]}"
        info["trace_tail"] = traceback.format_exc()[-700:]
    info["elapsed_s"] = round(time.time() - t0, 1)
    return info


def mask_c_safe(T, E, score, m):
    idx = np.flatnonzero(m & np.isfinite(score))
    if len(idx) < 25 or int(E[idx].sum()) < 8:
        return None
    return round(cindex(T[idx], E[idx], score[idx]), 5)


def summarize_pfn_arrays(oof_full, oof_bag, T, E, masks, anchor_rep0, bag_counts):
    out = {"n_scored_full": int(np.isfinite(oof_full).sum()), "n_scored_bag": int(np.isfinite(oof_bag).sum())}
    ok_f = np.isfinite(oof_full)
    ok_b = np.isfinite(oof_bag)
    if ok_f.sum() >= 60:
        out["full_C_on_scored"] = mask_c_safe(T, E, oof_full, ok_f)
        for mn, m in masks.items():
            out[f"full_C_{mn}"] = mask_c_safe(T, E, oof_full, m & ok_f)
    if ok_b.sum() >= 60:
        out["bag_C_on_scored"] = mask_c_safe(T, E, oof_bag, ok_b)
        out["bag_n_contexts_mean"] = round(float(bag_counts[ok_b].mean()), 2)
        for mn, m in masks.items():
            out[f"bag_C_{mn}"] = mask_c_safe(T, E, oof_bag, m & ok_b)
    # Blends with non-PFN anchor OOF on exactly the same scored rows (clean A/B on repeat 0).
    blends = {}
    for mode_name, arr, ok in (("full_ctx", oof_full, ok_f), ("bag_ctx", oof_bag, ok_b)):
        if ok.sum() < 60:
            continue
        base_r = rank01(anchor_rep0[ok])
        pf_r = rank01(arr[ok])
        row = {"spearman_anchor_vs_pfn": round(float(pd.Series(base_r).corr(pd.Series(pf_r), method="spearman")), 4)}
        for w in (0.0, 0.10, 0.20, 0.35):
            mix = (1.0 - w) * base_r + w * pf_r
            mix_full = np.full(len(T), np.nan)
            mix_full[ok] = mix
            row[f"w{int(round(w*100)):02d}"] = {
                "C": mask_c_safe(T, E, mix_full, ok)
            }
            for mn in ("tl_ecog", "s3_le1", "s3_zero", "tl_ecog_s3", "no_chemo"):
                if mn in masks:
                    row[f"w{int(round(w*100)):02d}"][f"C_{mn}"] = mask_c_safe(T, E, mix_full, masks[mn] & ok)
        blends[mode_name] = row
    out["blends_with_clean_anchor_on_scored"] = blends
    return out


# ==============================================================================
# JSON hygiene & hard final audit (ONLY aggregate stats leave the private kernel)
# ==============================================================================
def clean_json(obj, depth=0):
    if depth > 25:
        return None
    if isinstance(obj, dict):
        return {str(k): clean_json(v, depth + 1) for k, v in obj.items() if k != "_masks"}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean_json(v, depth + 1) for v in list(obj)[:200]]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if obj is None or isinstance(obj, str):
        return str(obj)[:500] if isinstance(obj, str) else None
    return str(obj)[:200]


def audit_results(obj):
    """Raise AssertionError if any patient-level data, IDs or prediction vectors leaked into RESULTS."""
    cleaned = clean_json(obj)
    forbidden_keys = {"usubjid", "usubjids", "oof", "oof_store", "oof_pred", "predictions", "preds", "patient_ids", "submission", "submission_csv"}
    blob = json.dumps(cleaned, allow_nan=False)

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                assert str(k).lower() not in forbidden_keys, f"Forbidden key {k!r} in RESULTS"
                walk(v)
        elif isinstance(o, list):
            assert len(o) <= 200, f"Suspiciously long list (len={len(o)}) in RESULTS"
            for v in o:
                walk(v)
        elif o is not None and not isinstance(o, (bool, int, float, str)):
            raise AssertionError(f"Non-scalar leaf type {type(o)} in RESULTS")
        elif isinstance(o, str):
            assert len(o) <= 600, "Long string in RESULTS"

    walk(cleaned)
    assert len(blob) < 4_000_000, f"RESULTS JSON too large: {len(blob)} bytes"
    # Ensure no array of patient IDs (SELFTEST IDs or long hex tokens like 16-char IDs) appear.
    import re

    hex16 = re.findall(r"(?<![0-9a-f])[0-9a-f]{16,64}(?![0-9a-f])", blob)
    assert not hex16, f"Hex-looking identifier tokens in RESULTS: {len(hex16)}"
    return len(blob)


def save_results():
    cleaned = clean_json(RESULTS)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=1, allow_nan=False)
    os.replace(tmp, OUT_PATH)


# ==============================================================================
# Main benchmark
# ==============================================================================
def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass

    env = {
        "python_version": platform.python_version(),
        "cpu_count": CPU_COUNT,
        "threads_used_for_cat_xgb": min(4, CPU_COUNT),
        "packages": {},
    }
    for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "catboost", "torch"):
        try:
            env["packages"][pkg] = importlib_metadata.version(pkg)
        except Exception:
            env["packages"][pkg] = None
    RESULTS["env"] = env
    save_results()

    if SELFTEST:
        base, tabs = make_synthetic(n=1146)
    else:
        root = find_root()
        base, tabs = load_split(root, "train")
    base = base.reset_index(drop=True)
    log(f"Loaded train: {len(base)} rows x {base.shape[1]} columns; selftest={SELFTEST}")

    T = base.PROGRESSDAY.values.astype(float)
    E = base.PROGRESS.values.astype(int)
    n = len(T)

    prof = profile_data(base, tabs)
    prof.pop("_masks", None)
    # Keep zero-train column names capped in private JSON (column schema names only, never values).
    if "zero_train_cols" in prof:
        prof["zero_train_cols"] = [c for c in prof["zero_train_cols"][:65] if len(str(c)) <= 40]
    RESULTS["profile"] = prof

    masks = build_masks(base, tabs)
    RESULTS["mask_sizes"] = {k: int(v.sum()) for k, v in masks.items()}
    RESULTS["mask_event_rate"] = {
        k: (round(float(E[m].mean()), 4) if m.sum() > 0 else None) for k, m in masks.items()
    }
    masks["all"] = np.ones(n, dtype=bool)
    # Also evaluate on the complement of s3_le1 (general non-ML registry pool).
    save_results()

    # Visit schedule summary (quantiles of visit counts by day 99 -> intensity of registry follow-up).
    S_full = sched_block(tabs, list(base[ID].values))
    sched_prof = {}
    for c in S_full.columns:
        v = S_full[c].values.astype(float)
        vv = v[np.isfinite(v)]
        qvals = [round(float(np.quantile(vv, qq)), 2) for qq in (0.1, 0.25, 0.5, 0.75, 0.9)] if len(vv) else [None] * 5
        sched_prof[c] = {
            "q": qvals,
            "frac_ge3": round(float((v >= 3).mean()), 4) if c.startswith("n_") else None,
        }
    RESULTS["visit_schedule_summary"] = sched_prof
    save_results()

    t_feat = time.time()
    views = build_views(base, tabs)
    RESULTS["feature_view_shapes"] = {k: list(v.shape) for k, v in views.items()}
    RESULTS["feature_build_s"] = round(time.time() - t_feat, 2)
    save_results()
    log(f"Views built in {time.time()-t_feat:.1f}s: {RESULTS['feature_view_shapes']}")

    # Fixed literature prior scores (zero fitting -> zero overfit, reference baseline).
    fps = fixed_prior_scores(views)
    fps_res = {}
    for name, sc in fps.items():
        if isinstance(sc, np.ndarray):
            fps_res[name] = {f"c_{mk}": mask_c_safe(T, E, sc, mv) for mk, mv in masks.items()}
        else:
            fps_res[name] = sc
    RESULTS["fixed_prior_scores"] = fps_res
    save_results()

    if SELFTEST:
        folds = make_folds(T, E, k=2, repeats=1, seed=7)
    else:
        folds = make_folds(T, E, k=5, repeats=3, seed=2026)
    rep_ids = sorted({r for r, _, _ in folds})
    plan_by_rep = {r: [(tr, va) for rr, tr, va in folds if rr == r] for r in rep_ids}
    CV_BUDGET_S = 900.0 if SELFTEST else 2600.0

    plan = build_cv_plan()
    RESULTS["cv_plan_size"] = len(plan)
    results_cv = {}
    oof_store = {}  # RAM ONLY: never written to disk.
    oof_rep0_store = {}  # RAM ONLY.
    total_fit_errors = 0
    RESULTS["total_fit_errors"] = 0
    save_results()

    for vk, mk in plan:
        if (time.time() - T_START) > (CV_BUDGET_S if SELFTEST else 2700.0):
            RESULTS["cv_stopped_early_by_budget"] = True
            break
        tp = time.time()
        key = f"{vk}::{mk}"
        F = views[vk]
        rep_oofs = []
        rep_c_all = []
        fit_errs = []
        for r in rep_ids:
            oof = np.full(n, np.nan)
            for tr, va in plan_by_rep[r]:
                cols = usable_for_train(F.iloc[tr], min_diff=10)
                if not cols:
                    oof[va] = 0.0
                    continue
                model = MODEL_SPECS[mk]()
                try:
                    model.fit(F[cols].iloc[tr], T[tr], E[tr])
                    p = np.asarray(model.predict(F[cols].iloc[va]), float)
                    if not np.isfinite(p).all():
                        med_p = float(np.nanmedian(p[np.isfinite(p)])) if np.isfinite(p).any() else 0.0
                        p = np.nan_to_num(p, nan=med_p, posinf=med_p, neginf=med_p)
                    oof[va] = rank01(p)
                except Exception as e_fit:
                    fit_errs.append(f"{type(e_fit).__name__}: {str(e_fit)[:140]}")
                    oof[va] = 0.0
            oof_filled = np.where(np.isnan(oof), 0.0, oof)
            rep_oofs.append(rank01(oof_filled))
            rep_c_all.append(cindex(T, E, oof_filled))
        oof_mean = np.mean(rep_oofs, axis=0)
        oof_store[key] = oof_mean
        oof_rep0_store[key] = rep_oofs[0]
        total_fit_errors += len(fit_errs)
        RESULTS["total_fit_errors"] = total_fit_errors

        entry = {
            "c_mean": round(float(np.mean(rep_c_all)), 5),
            "c_rep_sd": round(float(np.std(rep_c_all)), 5),
            "c_pooled": round(cindex(T, E, oof_mean), 5),
            "n_cols": len(usable_for_train(F, min_diff=10)),
            "wall_s": round(time.time() - tp, 1),
        }
        for mk_name, mv in masks.items():
            entry[f"c_{mk_name}"] = mask_c_safe(T, E, oof_mean, mv)
        if fit_errs:
            RESULTS.setdefault("fit_errors", {})[key] = {"count": len(fit_errs), "sample": fit_errs[:2]}
        results_cv[key] = entry
        RESULTS["cv"] = results_cv
        save_results()
        log(
            f"{key:38s} C_all={entry['c_pooled']:.4f} "
            f"C_tl_ecog={entry.get('c_tl_ecog')} C_s3_le1={entry.get('c_s3_le1')} "
            f"({entry['wall_s']:.0f}s)"
        )

    # Fixed pre-specified blends (equal weight rank averages, no greedy weight fitting on OOF).
    blend_groups = {
        "blend_cox_clin_base": [
            ("V_clin", "cox15"), ("V_base_prior", "cox15"), ("V_base_pt", "cox15"),
            ("V_clin", "cox_opp25"), ("V_base_prior", "cox_opp25"),
        ],
        "blend_cox_prior_soft": [
            ("V_clin", "cox_prior_soft"), ("V_base_prior", "cox_prior_soft"),
            ("V_traj_tot", "cox_prior_soft"), ("V_base_pt", "cox_prior_soft"),
        ],
        "blend_pairs_clin": [
            ("V_clin", "pairs03"), ("V_clin", "pairs15"),
            ("V_base_prior", "pairs15"), ("V_lm", "pairs15"),
        ],
        "blend_aft_trees": [
            ("V_clin", "xgb_aft_d2"), ("V_traj_tot", "xgb_aft_d1"),
            ("V_base_prior", "xgb_aft_d2"), ("V_base_pt", "xgb_aft_d2"),
            ("V_clin", "cat_aft"), ("V_base_prior", "cat_aft"),
        ],
        "blend_cat_cox_clin": [
            ("V_clin", "cat_cox"), ("V_traj_tot", "cat_cox"), ("V_base_prior", "cat_cox"),
        ],
    }
    blends_out = {}
    blend_vecs = {}
    for bname, members in blend_groups.items():
        present = [oof_store[f"{v}::{m}"] for v, m in members if f"{v}::{m}" in oof_store]
        if present:
            vec = np.mean([rank01(vv) for vv in present], axis=0)
            blend_vecs[bname] = vec
            blends_out[bname] = {
                "n_members": len(present),
                **{f"c_{mn}": mask_c_safe(T, E, vec, mv) for mn, mv in masks.items()},
            }
    # Cross-family 50/50 blends among the 5 broad groups.
    names_b = list(blend_vecs.keys())
    for i in range(len(names_b)):
        for j in range(i + 1, len(names_b)):
            a, b = names_b[i], names_b[j]
            mix = 0.5 * rank01(blend_vecs[a]) + 0.5 * rank01(blend_vecs[b])
            r_ab = float(pd.Series(blend_vecs[a]).corr(pd.Series(blend_vecs[b]), method="spearman"))
            blends_out[f"50_50__{a}__{b}"] = {
                "spearman_parts": round(r_ab, 4),
                **{f"c_{mn}": mask_c_safe(T, E, mix, masks[mn]) for mn in ("all", "tl_ecog", "s3_le1", "s3_zero", "not_tl_ecog") if mn in masks},
            }
    RESULTS["blends_fixed"] = blends_out
    save_results()
    log("Fixed blends computed")

    # Subset transfer tests: fixed holdout of target subgroup, train on (A) non-target vs (B) random registry,
    # with identical training set size and the exact same validation rows. Paired difference per repeat.
    transfer_out = {}
    if (time.time() - T_START) < 3400:
        transfer_specs = [
            ("V_base_pt", "cox15"), ("V_base_prior", "cox15"), ("V_base_prior", "xgb_aft_d2"),
            ("V_clin", "cox15"), ("V_clin", "xgb_aft_d2"), ("V_clin", "cat_cox"),
            ("V_traj_tot", "cox15"), ("V_traj_tot", "xgb_aft_d2"),
            ("V_lm", "cox15"), ("V_lm", "cox_prior_soft"),
        ]
        for ti, tname in enumerate(("tl_ecog", "s3_le1")):
            tm = masks[tname]
            t_idx = np.flatnonzero(tm)
            non_t_idx = np.flatnonzero(~tm)
            if len(t_idx) < 60 or len(non_t_idx) < 60:
                transfer_out[tname] = {"skipped": f"too_small_tl={len(t_idx)}_non_tl={len(non_t_idx)}"}
                continue
            rng_v = np.random.default_rng(8800 + ti)
            n_val = min(len(t_idx), max(40, min(300, len(t_idx) // 2)))
            val_idx = np.sort(rng_v.choice(t_idx, size=n_val, replace=False))
            val_mask_bool = np.zeros(n, dtype=bool)
            val_mask_bool[val_idx] = True
            # Random training pool = all patients EXCEPT fixed validation indices (so both pools exclude val_TL).
            pool_rand = np.flatnonzero(~val_mask_bool)
            n_tr = min(350, len(non_t_idx), len(pool_rand))
            n_tr = max(30, n_tr)
            t_rows = {}
            for vk, mk in transfer_specs:
                F = views[vk]
                ca, cb, diffs = [], [], []
                for rep in range(5):
                    rng = np.random.default_rng(12000 + ti * 1000 + rep * 37 + len(transfer_specs) * 0)
                    tr_a = rng.choice(non_t_idx, size=n_tr, replace=False)
                    tr_b = rng.choice(pool_rand, size=n_tr, replace=False)
                    cols_a = usable_for_train(F.iloc[tr_a], min_diff=5)
                    cols_b = usable_for_train(F.iloc[tr_b], min_diff=5)
                    # Use common column set usable in BOTH training sets for fair comparison!
                    common = [c for c in cols_a if c in set(cols_b)]
                    if len(common) < 5:
                        continue
                    try:
                        ma = MODEL_SPECS[mk]().fit(F[common].iloc[tr_a], T[tr_a], E[tr_a])
                        mb = MODEL_SPECS[mk]().fit(F[common].iloc[tr_b], T[tr_b], E[tr_b])
                        pa = np.asarray(ma.predict(F[common].iloc[val_idx]), float)
                        pb = np.asarray(mb.predict(F[common].iloc[val_idx]), float)
                        if np.isfinite(pa).all() and np.isfinite(pb).all():
                            ca_i = cindex(T[val_idx], E[val_idx], pa)
                            cb_i = cindex(T[val_idx], E[val_idx], pb)
                            ca.append(ca_i)
                            cb.append(cb_i)
                            diffs.append(ca_i - cb_i)
                    except Exception as e_tr:
                        transfer_out.setdefault("errors", []).append(f"{vk}::{mk}: {str(e_tr)[:100]}")
                if diffs:
                    t_rows[f"{vk}::{mk}"] = {
                        "C_train_non_target": round(float(np.mean(ca)), 5),
                        "C_train_random": round(float(np.mean(cb)), 5),
                        "paired_diff_non_minus_rand": round(float(np.mean(diffs)), 5),
                        "sd_paired_diff": round(float(np.std(diffs, ddof=1)), 5) if len(diffs) > 1 else 0.0,
                    }
            transfer_out[tname] = {
                "n_target_total": int(len(t_idx)),
                "n_val_heldout": int(len(val_idx)),
                "n_train_each": int(n_tr),
                "results": t_rows,
            }
            RESULTS["transfer_nonTL_to_TL"] = transfer_out
            save_results()
            log(f"Transfer test {tname} done (val={len(val_idx)}, n_tr={n_tr})")

    # Protocol-thinning stress test: train on regular features, predict on protocol-window-thinned visit tables.
    stress_out = {}
    if (time.time() - T_START) < (1100 if SELFTEST else 4200):
        try:
            t_st = time.time()
            stress_views = build_views(base, thin_longitudinal(tabs))
            stress_pairs = [
                ("V_traj_tot", "cox15"), ("V_traj_tot", "xgb_aft_d2"), ("V_traj_tot", "cat_cox"),
                ("V_win_tot", "cox15"), ("V_win_tot", "xgb_aft_d2"),
                ("V_win_mh", "cox15"), ("V_win_mh", "cat_aft"),
                ("V_clin", "cox15"), ("V_clin", "cat_cox"),
                ("V_base_prior_sched", "cox15"),
                ("V_base_prior", "cox15"),  # Control: no visit tables -> delta_C must be 0.
            ]
            rep0_plan = plan_by_rep[rep_ids[0]]
            for vk, mk in stress_pairs:
                Fc = views[vk]
                Fs = stress_views[vk].reindex(columns=Fc.columns)
                oc = np.full(n, np.nan)
                os_ = np.full(n, np.nan)
                for tr, va in rep0_plan:
                    cols = usable_for_train(Fc.iloc[tr], min_diff=10)
                    if not cols:
                        oc[va] = 0.0
                        os_[va] = 0.0
                        continue
                    m = MODEL_SPECS[mk]().fit(Fc[cols].iloc[tr], T[tr], E[tr])
                    oc[va] = rank01(np.asarray(m.predict(Fc[cols].iloc[va]), float))
                    os_[va] = rank01(np.asarray(m.predict(Fs[cols].iloc[va]), float))
                stress_out[f"{vk}::{mk}"] = {
                    "c_clean": round(cindex(T, E, oc), 5),
                    "c_thinned": round(cindex(T, E, os_), 5),
                    "delta_C_thinned_minus_clean": round(cindex(T, E, os_) - cindex(T, E, oc), 5),
                    "spearman_clean_vs_thinned": round(float(pd.Series(oc).corr(pd.Series(os_), method="spearman")), 4),
                    "c_thinned_tl_ecog": mask_c_safe(T, E, os_, masks["tl_ecog"]),
                    "c_thinned_s3_le1": mask_c_safe(T, E, os_, masks["s3_le1"]),
                }
                RESULTS["stress_thin_visits"] = stress_out
                save_results()
            RESULTS["stress_thin_visits_wall_s"] = round(time.time() - t_st, 1)
            save_results()
            log(f"Stress thinning done in {time.time()-t_st:.0f}s")
        except Exception as e_s:
            RESULTS["stress_thin_visits"] = {"error": f"{type(e_s).__name__}: {str(e_s)[:200]}"}
            save_results()

    # SurvivalPFN on V_lm (80 cols <=95, raw features, full context and 5-context bagging) on repeat-0 folds.
    # Anchor for A/B blend = repeat-0 OOF of fixed blend_cox_clin_base computed on repeat 0 only (clean non-PFN ref).
    anchor_members = [
        k for k in ("V_clin::cox15", "V_base_prior::cox15", "V_base_pt::cox15", "V_clin::cox_opp25", "V_base_prior::cox_opp25")
        if k in oof_rep0_store
    ]
    anchor_r0 = (
        np.mean([rank01(oof_rep0_store[k]) for k in anchor_members], axis=0)
        if anchor_members else np.full(n, 0.5)
    )
    masks_for_pfn = {k: v for k, v in masks.items() if k != "all"}
    RESULTS["survivalpfn"] = run_survivalpfn(
        views["V_lm"], T, E, folds, masks_for_pfn, anchor_r0,
        budget_s=2400.0,
    )
    RESULTS.pop("survivalpfn_partial", None)
    save_results()

    RESULTS["total_wall_s_final"] = round(time.time() - T_START, 1)
    RESULTS["status"] = "complete"
    json_bytes = audit_results(RESULTS)
    RESULTS["audit_ok"] = True
    RESULTS["audit_json_bytes"] = json_bytes
    save_results()
    log(f"ALL DONE. Total elapsed {time.time() - T_START:.1f}s. audit_ok=True. JSON bytes={json_bytes}")
    if SELFTEST:
        assert RESULTS.get("total_fit_errors", 0) == 0, f"SELFTEST had fit errors: {RESULTS.get('fit_errors')}"
        max_c = max(v["c_pooled"] for v in results_cv.values())
        assert max_c > 0.58, f"SELFTEST max C too low ({max_c:.4f}) - check feature/model pipeline signal flow!"
        assert "results" in (transfer_out.get("tl_ecog") or {}), f"SELFTEST transfer test missing: {transfer_out.get('tl_ecog')}"
        assert "V_traj_tot::cox15" in stress_out, f"SELFTEST stress missing: {list(stress_out)[:5]}"
        assert any(c.startswith("lastd_") and bool(np.isnan(S_full[c].values.astype(float)).any()) for c in S_full.columns), "SELFTEST must include NaN lastd_* schedule values!"
        st_ctl = stress_out.get("V_base_prior::cox15", {})
        assert abs(st_ctl.get("delta_C_thinned_minus_clean", 99)) < 1e-6, f"Control V_base_prior should not change under visit thinning: {st_ctl}"


def make_synthetic(n=1146):
    """Synthetic schema-complete dataset for offline testing ONLY (no patient data, no Kaggle calls)."""
    rng = np.random.default_rng(123)
    ids = [f"TESTPID{ k:07d}" for k in range(n)]
    base = pd.DataFrame({"USUBJID": ids, "STUDYTYPE": np.full(n, 2)})
    base["AGEGROUP"] = rng.integers(1, 6, n)
    base["MENOSTAT"] = rng.choice([1, 2], n, p=[0.1, 0.9])
    base["ETHNIC"] = rng.choice([1, 2, 3, 97, 98], n, p=[0.8, 0.05, 0.1, 0.03, 0.02])
    base["STAGEINIT"] = rng.choice(list(range(1, 9)), n)
    base["STAGEBSL"] = rng.choice([7, 8], n, p=[0.2, 0.8])
    base["STAGEINITDAY"] = -rng.integers(10, 3000, n)
    base["META"] = rng.integers(0, 2, n)
    base["LOC"] = rng.integers(0, 2, n)
    base["HISTGRAD"] = rng.choice([1, 2, 3, 4, 99], n, p=[0.15, 0.45, 0.28, 0.02, 0.1])
    base["AEACNRIB"] = rng.choice([0, 1, 2, np.nan], n)
    for k in range(1, 7):
        base[f"METALOC{k}"] = rng.binomial(1, 0.25, n)
    for k in range(1, 4):
        base[f"RECSTATUS{k}"] = rng.choice([0.0, 1.0, np.nan], n, p=[0.4, 0.5, 0.1])
    for k in range(1, 5):
        base[f"THERAPY{k}"] = rng.binomial(1, 0.12 if k == 4 else 0.35, n)
    base["THERAPY5"] = 0
    alias_cols = {}
    for i in range(1, 60):
        alias_cols[f"ALIAS{i}"] = np.zeros(n)
    base = pd.concat([base, pd.DataFrame(alias_cols, index=base.index)], axis=1)
    base["SAECOUNT"] = rng.poisson(0.8, n)
    base["CTCCOUNT"] = rng.poisson(1.5, n)
    base["MHCOUNT"] = rng.poisson(4.0, n)
    base["CMCOUNT"] = rng.poisson(6.0, n)
    sp_cols = {}
    for pref, rng_max, skip in (
        ("SAESOC_", 17, ()), ("SAEHLG_", 41, (13, 22)), ("CTCSOC_", 17, ()), ("CTCHLG_", 25, ()),
        ("MHSOC_", 24, ()), ("MHHLG_", 72, ()), ("CMATC_", 70, (65,)),
    ):
        for j in range(1, rng_max + 1):
            if j in skip:
                continue
            sp_cols[f"{pref}{j}"] = np.where(rng.random(n) < 0.02, rng.integers(1, 3, n), 0)
    base = pd.concat([base, pd.DataFrame(sp_cols, index=base.index)], axis=1)

    # Build long visit tables with learnable ECOG/QS signals and varied visit density.
    ecog_map = {}
    specs = [
        ("VS", "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("ECG", "ECGDAY", ["QTCFTIME", "QTINTERV", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT"]),
        ("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", "QSDAY", ["SCORE4", "SCORE5"]),
    ]
    latent_risk = rng.normal(0.0, 0.8, n)  # unobserved frailty driving both ECOG worsening & hazard
    tabs = {}
    for name, dayc, vals in specs:
        rows = []
        for k, pid in enumerate(ids):
            nv = int(rng.integers(1, 11))
            days = rng.uniform(-35, 99, size=nv)
            for d in days:
                r = {ID: pid, dayc: round(float(d), 1)}
                for v in vals:
                    if v == "ECOG":
                        ev = np.clip(round(0.7 + latent_risk[k] * 0.9 + rng.normal(0, 0.5)), 0, 4)
                        r[v] = float(ev)
                    elif v == "WEIGHT":
                        r[v] = float(rng.normal(68, 12))
                    elif v == "HEIGHT":
                        r[v] = float(rng.normal(165, 6))
                    elif v in ("QRSINTERV", "PRINTERV"):
                        r[v] = float(rng.normal(95 if v == "QRSINTERV" else 160, 15))
                    else:
                        r[v] = float(rng.uniform(0, 100))
                rows.append(r)
        tabs[name] = pd.DataFrame(rows)
    ec_by_id = {pid: i for i, pid in enumerate(ids)}
    for pid, val in tabs["ECOG"].groupby(ID).ECOG.median().items():
        if pid in ec_by_id:
            ecog_map[ec_by_id[pid]] = float(val)

    # Outcomes AFTER landmark day 99 (all PROGRESSDAY > 99 per data.md), driven by clinical factors + frailty.
    grade_clean = np.where(np.isin(base["HISTGRAD"].values, [1, 2, 3, 4]), base["HISTGRAD"].values, 2.0)
    sites_n = base[[f"METALOC{k}" for k in range(1, 7)]].sum(axis=1).values.astype(float)
    ecog_arr = np.array([ecog_map[k] for k in range(n)])
    log_hr_true = 0.32 * (grade_clean - 2.0) + 0.14 * (sites_n - 1.5) + 0.45 * ecog_arr + 0.65 * latent_risk
    t_post = rng.exponential(950.0, n) * np.exp(-np.clip(log_hr_true, -3, 3))
    c_post = rng.uniform(250, 2600, n)
    t_obs = np.minimum(t_post, c_post)
    T = np.maximum(100 + np.floor(t_obs), 101).astype(float)
    E = (t_post <= c_post).astype(int)
    base["PROGRESSDAY"] = T
    base["PROGRESS"] = E

    for name in PRIOR_TABLES:
        rows = []
        for pid in ids:
            m = rng.integers(0, 4)
            for _ in range(m):
                if name == "PriorMED":
                    st = int(rng.integers(-2500, 80))
                    en = st + int(rng.integers(60, 1200))
                    end_val = float(en) if en <= 99 else np.nan
                    rows.append({
                        ID: pid, "PTMEDNAM": int(rng.integers(1, 7)), "PTMEDSTARTDAY": float(st),
                        "PTMEDENDDAY": end_val, "PTMEDSET": float(rng.choice([1, 2, 3])),
                        "PTMEDBRESP": np.nan if np.isnan(end_val) else float(rng.choice([1, 2, 3, 4])),
                        "PTMEDREAS": np.nan if np.isnan(end_val) else float(rng.choice([1, 2])),
                    })
                elif name == "PriorRAD":
                    st = int(rng.integers(-1500, 80))
                    rows.append({
                        ID: pid, "RADIOSTARTDAY": float(st), "RADIOENDDAY": float(min(99, st + 25)),
                        "RADIOSET": float(rng.choice([1, 2, 3])), "RADIOLOC": float(rng.integers(1, 7)),
                    })
                else:
                    rows.append({
                        ID: pid, "SURGERYDAY": float(rng.integers(-1500, 0)),
                        "SURGERYRESIDIS": float(rng.choice([0, 1, 98, 99])),
                    })
        df_p = pd.DataFrame(rows)
        if name == "PriorMED" and len(df_p):
            # Real PriorMED has some missing PTMEDSET / PTMEDBRESP codes (plus PTMEDNAM present per rows).
            idx_na = df_p.index[::13]
            df_p.loc[idx_na, "PTMEDSET"] = np.nan
        elif name == "PriorRAD" and len(df_p):
            df_p.loc[df_p.index[::9], "RADIOLOC"] = np.nan
        elif name == "PriorSUR" and len(df_p):
            df_p.loc[df_p.index[::11], "SURGERYRESIDIS"] = np.nan
        tabs[name] = df_p
    # Simulate real-data patients with ZERO records in QS2 / ECG (makes lastd_QS2 / lastd_ECG NaN in sched_block).
    drop_qs2 = set(base[ID].iloc[::8].tolist())
    drop_ecg = set(base[ID].iloc[5::9].tolist())
    tabs["QS2"] = tabs["QS2"][~tabs["QS2"][ID].isin(drop_qs2)].reset_index(drop=True)
    tabs["ECG"] = tabs["ECG"][~tabs["ECG"][ID].isin(drop_ecg)].reset_index(drop=True)
    return base, tabs


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        RESULTS["status"] = "fatal_error"
        RESULTS["fatal_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        RESULTS["fatal_trace"] = traceback.format_exc()[-1500:]
        try:
            save_results()
        except Exception:
            pass
        raise
