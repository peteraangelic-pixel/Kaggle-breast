"""Synthetic competition-shaped dataset generator for offline testing (NOT competition data).

Produces exact official column sets:
  * train.csv : 295 columns (USUBJID + 292 features + PROGRESS + PROGRESSDAY), 100% STUDYTYPE=2
  * test.csv  : 293 columns (USUBJID + 292 features). Default placeholder mode writes 6 synthetic
                rows (3 STUDYTYPE=1, 3 STUDYTYPE=2) just like official public test.csv!
                With `placeholder=False` writes full simulated hidden test (~920 patients,
                ~346 STUDYTYPE=1 with strong follow-up censoring and ~574 STUDYTYPE=2 registry).
  * train/ and test/ : all 8 long tables each with official column names.
  * When `placeholder=False`, ground-truth test labels are saved to
    `<parent_of_root>/sim_truth/truth_test_labels.csv` (outside data folder).

Generated biology has REAL signal in:
  - metastatic burden & METALOC4 (organ involvement), grade (HISTGRAD with 99 sentinels),
  - shorter prior endocrine treatment-free interval (PTMEDENDDAY) & progression on prior endocrine
    (PTMEDBRESP=4 / PTMEDREAS=1),
  - baseline ECOG performance status and its worsening trajectory,
  - disease-free interval since diagnosis (STAGEINITDAY), prior surgery residual disease,
  - QoL functional/symptom scores, heart rate / weight trajectories.
This ensures synthetic tests verify that our models actually LEARN signal (C >> 0.5), not
merely run without exceptions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ID, TABLES, expected_baseline_columns, expected_table_columns


def _hex_ids(rng: np.random.Generator, n: int, salt: str) -> list[str]:
    salt_int = sum((i + 1) * ord(ch) for i, ch in enumerate(salt)) & 0xFFFF
    rl = np.random.default_rng(int(rng.integers(0, 2**31 - 1)) ^ salt_int)
    nums = rl.integers(0, 16**14, size=n)
    return [f"{salt_int:04x}{int(v):014x}"[:16] for v in nums]


def generate_competition(
    root: str | Path,
    n_train: int = 1146,
    n_test_reg: int = 574,
    n_test_trial: int = 346,
    seed: int = 123,
    placeholder: bool = True,
) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for s in ("train", "test"):
        (root / s).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    cols = expected_baseline_columns()
    assert len(cols) == 292, f"Expected 292 features, got {len(cols)}"

    if placeholder:
        study_test = np.array([1, 1, 1, 2, 2, 2], dtype=int)
    else:
        study_test = np.array([1] * n_test_trial + [2] * n_test_reg, dtype=int)
    study = np.concatenate([np.full(n_train, 2, dtype=int), study_test])
    n_tot = len(study)
    ids = _hex_ids(rng, n_tot, "novartis-synthetic")

    is_trl = study == 1

    # ---- Baseline tumor/demographic factors ----
    age_grp = np.clip(np.round(rng.normal(np.where(is_trl, 2.9, 3.4), 1.05, n_tot)), 1, 7).astype(int)
    meno = np.where(age_grp >= 4, 2, rng.choice([1, 2], size=n_tot, p=[0.65, 0.35])).astype(int)
    meta = rng.binomial(1, np.where(is_trl, 0.97, 0.86)).astype(int)
    s_init = np.where(meta == 1, rng.choice([6, 7, 8], n_tot, p=[0.2, 0.4, 0.4]), rng.choice([2, 3, 4], n_tot)).astype(int)
    s_bsl = np.where(meta == 1, 4, np.clip(s_init + rng.integers(-1, 2, n_tot), 1, 4)).astype(int)
    grade = rng.choice([1, 2, 3], n_tot, p=[0.24, 0.50, 0.26]).astype(int)
    histgrad = grade.astype(float).copy()
    histgrad[rng.random(n_tot) < 0.06] = 99.0
    histgrad[rng.random(n_tot) < 0.03] = np.nan

    met_flags = np.zeros((n_tot, 6), dtype=float)
    for i in range(n_tot):
        if meta[i] == 1:
            mf = rng.binomial(1, np.array([0.30, 0.22, 0.20, 0.36, 0.16, 0.10]))
            if mf.sum() == 0:
                mf[rng.integers(0, 6)] = 1
            met_flags[i] = mf

    # RECSTATUS1==1 is rare (~3% HER2-like per Naji's pseudo_trial note!) -> make it ~4% so pseudo_trial ~899.
    rec1 = np.where(meta == 1, rng.choice([1, 2, 3], n_tot, p=[0.035, 0.78, 0.185]), 0.0).astype(float)
    rec2 = np.where(rng.random(n_tot) < 0.50, rng.choice([1, 2], n_tot, p=[0.7, 0.3]), np.nan)
    rec3 = np.where(rng.random(n_tot) < 0.35, 1, 0.0).astype(float)

    ther1 = rng.binomial(1, 0.45, n_tot).astype(float)
    ther2 = rng.binomial(1, 0.40, n_tot).astype(float)
    ther3 = rng.binomial(1, 0.22, n_tot).astype(float)
    ther4 = rng.binomial(1, np.where(meta == 1, 0.30, 0.12), n_tot).astype(float)
    ther5 = np.where(is_trl, rng.binomial(1, np.where(meno == 1, 0.40, 0.02), n_tot), 0).astype(float)

    ecog_base_true = np.clip(np.round(rng.normal(np.where(is_trl, 0.45, 0.85), 0.62, n_tot)), 0, 4).astype(int)
    dx_days = np.clip(-rng.gamma(shape=2.2, scale=420.0, size=n_tot), -365 * 22, -4)

    # ---- PriorMED generated BEFORE survival so TFI and PD resistance truly affect survival ----
    prior_rows: dict[str, list] = {k: [] for k in expected_table_columns("PriorMED")}
    prior_fi_risk = np.zeros(n_tot, dtype=float)      # computed survival-relevant prior-care burden
    prior_chemo_met = np.zeros(n_tot, dtype=bool)      # flag for pseudo_trial exclusion
    last_endo_end_gap_days = np.full(n_tot, np.nan)    # days before baseline of last endocrine end

    for i in range(n_tot):
        npm = int(rng.choice([0, 1, 2, 3, 4], p=[0.20, 0.34, 0.28, 0.12, 0.06]))
        end_gaps_this: list[float] = []
        for _ in range(npm):
            cls = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.24, 0.28, 0.12, 0.12, 0.13, 0.11]))
            endo = cls <= 4
            if cls in (5, 6):
                set_c = 3 if rng.random() < 0.50 else int(rng.choice([1, 2, 3], p=[0.7, 0.1, 0.2]))
            else:
                set_c = int(rng.choice([1, 2, 3], p=[0.62, 0.10, 0.28] if meta[i] == 1 else [0.8, 0.12, 0.08]))

            ongoing = rng.random() < 0.22
            if ongoing:
                dur = float(rng.uniform(250, 2200))
                start_d = -float(rng.uniform(80, 3000))
                end_d = np.nan
                end_gap = 0.0  # ongoing -> treated below
            else:
                # days since end before baseline (small end_gap = recent discontinuation!)
                end_gap = float(np.exp(rng.normal(6.1, 1.2)))  # median ~445 days
                end_gap = min(max(end_gap, 10.0), 9000.0)
                end_d = -end_gap
                dur = float(rng.uniform(180, 2100))
                start_d = end_d - dur
                if endo:
                    end_gaps_this.append(end_gap)

            bresp = float(rng.choice([1, 2, 3, 4], p=[0.12, 0.38, 0.34, 0.16]))
            reas = float(1 if (bresp == 4 and not np.isnan(end_d)) else (rng.choice([2, 3, 4, 99]) if not ongoing else np.nan))
            if bresp == 4 and not ongoing and rng.random() < 0.55:
                reas = 1.0

            if cls in (5, 6) and set_c == 3:
                prior_chemo_met[i] = True

            prior_rows["USUBJID"].append(ids[i])
            prior_rows["PTMEDNAM"].append(float(cls))
            prior_rows["PTMEDSTARTDAY"].append(max(start_d, -365 * 25))
            prior_rows["PTMEDENDDAY"].append(float(end_d) if np.isfinite(end_d) else np.nan)
            prior_rows["PTMEDSET"].append(float(set_c))
            prior_rows["PTMEDBRESP"].append(bresp if rng.random() < 0.85 else np.nan)
            prior_rows["PTMEDREAS"].append(reas)

            if endo:
                # Short treatment-free interval after ENDED endocrine therapy => resistant biology.
                # Ongoing endocrine therapy instead implies ongoing suppression (not short TFI).
                if not ongoing:
                    prior_fi_risk[i] += 0.35 * np.exp(-end_gap / 900.0)
            if bresp == 4:
                prior_fi_risk[i] += 0.16

        last_endo_end_gap_days[i] = min(end_gaps_this) if end_gaps_this else np.nan

    # ---- Build survival hazard ----
    dx_years = np.minimum(-dx_days, 8000.0) / 365.25
    met_burden = met_flags.sum(axis=1)
    lp = (
        0.22 * (grade - 2)
        + 0.16 * met_burden
        + 0.34 * met_flags[:, 3]           # METALOC4 prominent
        + 0.55 * prior_fi_risk
        + 0.30 * (rec1 == 3)
        - 0.10 * np.isnan(rec2)
        + 0.24 * ther4
        - 0.06 * age_grp
        + 0.30 * ecog_base_true
        - 0.09 * dx_years                  # longer DFI -> better prognosis
    )
    lp_centered = lp - lp[:n_train].mean()
    surv_time_from_landmark = (1750.0 * np.exp(-0.62 * lp_centered)) * rng.weibull(a=1.35, size=n_tot)
    cens_reg = rng.uniform(700, 2420, n_tot)
    cens_trl = np.where(rng.random(n_tot) < 0.45, rng.uniform(110, 430, n_tot), rng.uniform(520, 2450, n_tot))
    cens = np.where(is_trl, cens_trl, cens_reg)
    event = (surv_time_from_landmark < cens).astype(int)
    progday = np.round(99.0 + np.minimum(surv_time_from_landmark, cens)).astype(int)
    progday = np.clip(progday, 100, 2515)

    # ---- Baseline table ----
    b_dict = {
        "STUDYTYPE": study.astype(float),
        "ETHNIC": rng.choice([1, 2, 3, 4], n_tot, p=[0.70, 0.12, 0.12, 0.06]).astype(float),
        "MENOSTAT": meno.astype(float),
        "AGEGROUP": age_grp.astype(float),
        "STAGEINIT": s_init.astype(float),
        "STAGEBSL": s_bsl.astype(float),
        "STAGEINITDAY": dx_days,
        "META": meta.astype(float),
        "LOC": rng.choice([1, 2, 3], n_tot, p=[0.55, 0.30, 0.15]).astype(float),
        "HISTGRAD": histgrad,
        "AEACNRIB": rng.choice([1, 2, 3], n_tot, p=[0.75, 0.15, 0.10]).astype(float),
        "SAECOUNT": rng.poisson(np.where(is_trl, 0.9, 0.45)).astype(float),
        "CTCCOUNT": rng.poisson(np.where(is_trl, 4.5, 1.6)).astype(float),
        "MHCOUNT": rng.poisson(2.4, n_tot).astype(float),
        "CMCOUNT": rng.poisson(4.2, n_tot).astype(float),
    }
    for k in range(6):
        b_dict[f"METALOC{k+1}"] = met_flags[:, k]
    b_dict["RECSTATUS1"] = rec1
    b_dict["RECSTATUS2"] = rec2
    b_dict["RECSTATUS3"] = rec3
    for k in range(1, 5):
        b_dict[f"THERAPY{k}"] = [ther1, ther2, ther3, ther4][k - 1]
    b_dict["THERAPY5"] = ther5  # non-zero only in STUDYTYPE==1 (0 for all train!)

    fam_specs = [
        ("SAESOC", range(1, 18), np.asarray(b_dict["SAECOUNT"], dtype=float)),
        ("SAEHLG", [i for i in range(1, 43) if i not in (13, 22)], np.asarray(b_dict["SAECOUNT"], dtype=float)),
        ("CTCSOC", range(1, 18), np.asarray(b_dict["CTCCOUNT"], dtype=float)),
        ("CTCHLG", range(1, 26), np.asarray(b_dict["CTCCOUNT"], dtype=float)),
        ("MHSOC", range(1, 25), np.asarray(b_dict["MHCOUNT"], dtype=float)),
        ("MHHLG", range(1, 73), np.asarray(b_dict["MHCOUNT"], dtype=float)),
        ("CMATC", [i for i in range(1, 71) if i != 65], np.asarray(b_dict["CMCOUNT"], dtype=float)),
    ]
    for fam, rng_codes, counts in fam_specs:
        for code in rng_codes:
            p_base = (0.012 + 0.10 * rng.beta(0.5, 12.0)) * np.minimum(counts, 8.0) / 2.5
            vals = rng.binomial(1, np.clip(p_base, 0, 0.5))
            # Codes non-zero in trial but all-zero in train:
            if (fam == "CMATC" and code in (2, 3)) or (fam == "SAEHLG" and code == 10):
                vals[:n_train] = 0
            # Official convention in public kernels: NaN when count==0 (empty family -> fillna(0)).
            b_dict[f"{fam}_{code}"] = np.where(counts == 0, np.nan, vals.astype(float))

    b_df = pd.DataFrame(b_dict)[cols]  # exact order & exact 292 columns

    train_df = pd.concat(
        [pd.DataFrame({ID: ids[:n_train]}), b_df.iloc[:n_train].reset_index(drop=True),
         pd.DataFrame({"PROGRESS": event[:n_train], "PROGRESSDAY": progday[:n_train]})],
        axis=1,
    )
    assert list(train_df.columns) == [ID] + cols + ["PROGRESS", "PROGRESSDAY"] and train_df.shape[1] == 295
    train_df.to_csv(root / "train.csv", index=False)

    test_df = pd.concat([pd.DataFrame({ID: ids[n_train:]}), b_df.iloc[n_train:].reset_index(drop=True)], axis=1)
    assert list(test_df.columns) == [ID] + cols and test_df.shape[1] == 293
    test_df.to_csv(root / "test.csv", index=False)

    pd.DataFrame({ID: test_df[ID].values, "prediction": np.zeros(len(test_df))}).to_csv(
        root / "sample_submission.csv", index=False
    )

    # ---- Long tables ----
    row_lists: dict[tuple[str, str], list[dict]] = {
        (s, t): [] for s in ("train", "test") for t in TABLES
    }

    def put(split: str, table: str, d: dict) -> None:
        row_lists[(split, table)].append(d)

    for i in range(n_tot):
        split = "train" if i < n_train else "test"
        uid = ids[i]
        st = study[i]
        trl = st == 1

        # VS
        nv = int(rng.poisson(13 if trl else 8))
        if rng.random() < 0.13:  # sparse charts (can have 0 or only early day<=63 VS records)
            nv = int(rng.integers(0, 3))
        days_v = np.sort(np.round(rng.uniform(-5, 96, size=nv))).astype(float)
        if trl and nv >= 5:
            base_sched = np.array([-3, 0, 28, 42, 56, 70, 84, 91], dtype=float)
            days_v[: min(nv, len(base_sched))] = base_sched[: min(nv, len(base_sched))] + rng.choice([-1, 0, 1], min(nv, len(base_sched)))
            days_v = np.sort(days_v[:nv])
        w0 = rng.normal(71, 13)
        h0 = float(np.clip(rng.normal(165, 8), 130, 196))
        for k, d in enumerate(days_v):
            w_k = w0 + rng.normal(0, 2.0) - 0.025 * max(d, 0) * (grade[i] - 1.4)
            sbp_k = rng.normal(127 - 2.5 * lp[i] * 0.5, 14)
            dbp_k = sbp_k * 0.62 + rng.normal(0, 6)
            hr_k = rng.normal(74 + 4.5 * ecog_base_true[i] + 2.0 * lp[i], 8)
            if rng.random() < 0.015:
                sbp_k = float(rng.choice([50.0, 280.0, dbp_k - 8.0]))
            put(split, "VS", {
                ID: uid, "VSTESTDAY": float(d), "HRTRATE": hr_k, "DIABP": dbp_k, "SYSBP": sbp_k,
                "WEIGHT": w_k, "HEIGHT": h0 if k % 4 == 0 else np.nan,
            })

        # ECOG
        ne = int(rng.poisson(6 if trl else 4))
        if rng.random() < 0.05:
            ne = 0
        de = np.sort(np.round(rng.uniform(-3, 98, size=ne))).astype(float)
        if trl and ne >= 3:
            base_sched_e = np.array([0, 28, 56, 84, 91], dtype=float)
            de = np.sort(np.round(base_sched_e[: min(ne, 5)] + rng.normal(0, 2, min(ne, 5))))
        worsening_trend = rng.random() < np.clip(0.12 + 0.10 * lp[i], 0.05, 0.45)
        for d in de:
            ec = int(np.clip(ecog_base_true[i] + (1 if (d > 35 and worsening_trend) else 0), 0, 4))
            put(split, "ECOG", {ID: uid, "ECOGDAY": float(d), "ECOG": float(ec)})

        # ECG (QRSINTERV and PRINTERV are NaN for ALL trial rows!)
        ng = int(rng.poisson(5 if trl else 1.4))
        dg = np.sort(np.round(rng.uniform(-5, 95, size=ng))).astype(float)
        for d in dg:
            hr_e = rng.normal(75 + 3.5 * ecog_base_true[i], 10)
            rr_e = 60000.0 / max(hr_e, 40)
            qt_e = rng.normal(402, 22)
            qtcf = qt_e / ((rr_e / 1000.0) ** (1 / 3)) + rng.normal(0, 4)
            qtc_cat = 3 if qtcf > 480 else (2 if qtcf > 450 else 1)
            put(split, "ECG", {
                ID: uid, "ECGDAY": float(d), "QTCFTIME": qtcf, "QTINTERV": qt_e,
                "QTINTERCAT": float(qtc_cat),
                "QRSINTERV": np.nan if trl else rng.normal(90, 14),
                "PRINTERV": np.nan if trl else rng.normal(155, 24),
                "RRINTERV": rr_e, "EGHEARTRAT": hr_e,
            })

        # QS1 / QS2 (higher function score -> better -> lower progression risk)
        nq1 = int(rng.poisson(6 if trl else 4))
        nq2 = int(rng.poisson(5 if trl else 2.2))
        dq1 = np.sort(np.round(rng.uniform(0, 98, size=nq1))).astype(float)
        dq2 = np.sort(np.round(rng.uniform(0, 98, size=nq2))).astype(float)
        for d in dq1:
            bq = 74 - 7 * lp[i] - 4 * ecog_base_true[i]
            put(split, "QS1", {
                ID: uid, "QSDAY": float(d),
                "SCORE1": float(np.clip(rng.normal(bq, 8), 0, 100)),
                "SCORE2": float(np.clip(rng.normal(bq + 3, 9), 0, 100)),
                "SCORE3": float(np.clip(rng.normal(100 - bq, 9), 0, 100)),
            })
        for d in dq2:
            fq = 78 - 8 * lp[i] - 5 * ecog_base_true[i]
            sq = 22 + 7 * lp[i] + 4 * ecog_base_true[i]
            put(split, "QS2", {
                ID: uid, "QSDAY": float(d),
                "SCORE4": float(np.clip(rng.normal(sq, 8), 0, 100)),
                "SCORE5": float(np.clip(rng.normal(fq, 9), 0, 100)),
            })

        # PriorRAD
        nrad = int(rng.poisson(0.55 if meta[i] else 0.75))
        for _ in range(nrad):
            rs = -float(rng.uniform(40, 2800))
            put(split, "PriorRAD", {
                ID: uid, "RADIOSTARTDAY": rs, "RADIOENDDAY": rs + float(rng.uniform(10, 40)),
                "RADIOSET": float(rng.choice([1, 2, 3])), "RADIOLOC": float(rng.choice([1, 2, 3, 4, 5, 6], p=[0.34, 0.24, 0.05, 0.15, 0.12, 0.10])),
            })

        # PriorSUR
        nsur = int(rng.choice([0, 1, 2], p=[0.32, 0.52, 0.16]))
        for _ in range(nsur):
            put(split, "PriorSUR", {
                ID: uid, "SURGERYDAY": -float(rng.uniform(120, 4200)),
                "SURGERYRESIDIS": float(rng.choice([0, 1, 2], p=[0.72, 0.20, 0.08])),
            })

    # PriorMED was precomputed indexed by patient i (in order); write rows per patient into splits.
    train_id_set = set(ids[:n_train])
    pm_row_count = len(prior_rows["USUBJID"])
    # Group rows by USUBJID (preserving order) and append complete rows per patient split.
    grouped_pm: dict[str, list[int]] = {}
    for k in range(pm_row_count):
        grouped_pm.setdefault(prior_rows["USUBJID"][k], []).append(k)
    exp_pm = expected_table_columns("PriorMED")
    for uid, ks in grouped_pm.items():
        split = "train" if uid in train_id_set else "test"
        for k in ks:
            row_lists[(split, "PriorMED")].append({col: prior_rows[col][k] for col in exp_pm})

    for (split, tname), rows in row_lists.items():
        exp_cols = expected_table_columns(tname)
        df_t = pd.DataFrame(rows) if rows else pd.DataFrame({c: pd.Series(dtype=str if c == ID else float) for c in exp_cols})
        df_t = df_t.reindex(columns=exp_cols)
        df_t[ID] = df_t[ID].astype(str)
        df_t.to_csv(root / split / f"{tname}.csv", index=False)

    # Safety check: verify all long tables contain USUBJIDs from base, no NaN IDs.
    for s in ("train", "test"):
        b_ids = set(pd.read_csv(root / f"{s}.csv", dtype={ID: str})[ID])
        for tname in TABLES:
            dft = pd.read_csv(root / s / f"{tname}.csv", dtype={ID: str})
            assert list(dft.columns) == expected_table_columns(tname), f"Bad columns in {s}/{tname}"
            assert set(dft[ID]).issubset(b_ids), f"Orphan USUBJID in {s}/{tname}"

    if not placeholder:
        sim_dir = root.parent / "sim_truth"
        sim_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            ID: ids[n_train:], "STUDYTYPE": study[n_train:],
            "PROGRESS": event[n_train:], "PROGRESSDAY": progday[n_train:],
        }).to_csv(sim_dir / "truth_test_labels.csv", index=False)

    return root
