"""Data discovery and loading for Kaggle notebooks and local runs.

Official archive layout (19 files, 676 columns in total):
    train.csv, test.csv, sample_submission.csv
    train/{VS,ECOG,ECG,QS1,QS2,PriorMED,PriorRAD,PriorSUR}.csv
    test/{VS,ECOG,ECG,QS1,QS2,PriorMED,PriorRAD,PriorSUR}.csv

USUBJID is a 16-character lowercase hex string and MUST be read as text
(otherwise IDs like '0000000000000123' lose leading zeros and fail matching).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
ID = "USUBJID"
TARGETS = ("PROGRESS", "PROGRESSDAY")

# Expected feature/target counts from the public data dictionary:
# 292 non-target feature columns + USUBJID = 293 columns in test.csv;
# + PROGRESS + PROGRESSDAY = 295 columns in train.csv.


def expected_baseline_columns() -> list[str]:
    cols = [
        "STUDYTYPE", "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL",
        "STAGEINITDAY", "META", "LOC",
    ]
    cols += [f"METALOC{i}" for i in range(1, 7)]
    cols += [f"RECSTATUS{i}" for i in range(1, 4)]
    cols += ["HISTGRAD", "AEACNRIB", "SAECOUNT"]
    cols += [f"SAESOC_{i}" for i in range(1, 18)]
    cols += [f"SAEHLG_{i}" for i in range(1, 42) if i not in (13, 22)]
    cols += ["CTCCOUNT"]
    cols += [f"CTCSOC_{i}" for i in range(1, 18)]
    cols += [f"CTCHLG_{i}" for i in range(1, 26)]
    cols += ["MHCOUNT"]
    cols += [f"MHSOC_{i}" for i in range(1, 25)]
    cols += [f"MHHLG_{i}" for i in range(1, 73)]
    cols += ["CMCOUNT"]
    cols += [f"CMATC_{i}" for i in range(1, 71) if i != 65]
    cols += [f"THERAPY{i}" for i in range(1, 6)]
    return cols


def expected_table_columns(table: str) -> list[str]:
    mapping = {
        "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
        "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
        "ECG": ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT",
                "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT"],
        "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
        "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
        "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY",
                     "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
        "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
        "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
    }
    return list(mapping[table])


def _looks_like_comp_root(p: Path) -> bool:
    return (p / "train.csv").is_file() and (p / "test.csv").is_file()


def find_data_root(explicit: str | os.PathLike | None = None) -> Path:
    """Locate competition files both locally and inside Kaggle (/kaggle/input/**)."""
    candidates: list[Path] = []
    if explicit is not None and str(explicit).strip():
        candidates.append(Path(explicit))
    env_dir = os.environ.get("NBC_DATA", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    for c in candidates:
        if _looks_like_comp_root(c):
            return c.resolve()
        # Allow passing an archive parent containing one subfolder with data.
        if c.is_dir():
            for sub in sorted(c.rglob("train.csv")):
                if _looks_like_comp_root(sub.parent) and (sub.parent / "sample_submission.csv").exists():
                    return sub.parent.resolve()

    # Kaggle competition mount(s) — prefer official competition mount `/kaggle/input/competitions/<slug>`
    # first (same priority order as validated public/day99 notebook on this competition), then legacy slug.
    for _cand in (
        Path("/kaggle/input/competitions/novartis-breastcancer"),
        Path("/kaggle/input/novartis-breastcancer"),
    ):
        if _looks_like_comp_root(_cand):
            return _cand.resolve()

    # Kaggle input mount (works both interactively and in competition rerun).
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        hits = [
            p.parent for p in kaggle_in.rglob("train.csv")
            if _looks_like_comp_root(p.parent)
        ]
        if hits:
            # Prefer competition mount or competition slug over unrelated datasets.
            def _prio(p: Path) -> tuple:
                s = str(p).lower()
                if "competitions/novartis-breastcancer" in s:
                    return (0, len(s))
                if "novartis-breastcancer" in s:
                    return (1, len(s))
                return (2, len(s))
            hits.sort(key=_prio)
            return hits[0].resolve()

    cwd = Path.cwd()
    parents = [cwd] + list(cwd.parents)[:3]
    for base in parents:
        for rel in ("data", "data/novartis-breastcancer", "data/raw", "."):
            p = base / rel
            if _looks_like_comp_root(p):
                return p.resolve()
    raise FileNotFoundError(
        "Competition data not found. Set NBC_DATA=/path/to/folder or attach the "
        "novartis-breastcancer competition data source."
    )


def read_csv_safe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={ID: str}, low_memory=False, encoding="utf-8")
    if ID in df.columns:
        df[ID] = df[ID].astype(str)
    return df


def load_split(root: str | os.PathLike, split: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    root = Path(root)
    base = read_csv_safe(root / f"{split}.csv")
    if ID not in base.columns:
        raise ValueError(f"{split}.csv is missing USUBJID")
    if not base[ID].is_unique:
        raise ValueError(f"{split}.csv has duplicate USUBJID values")

    tabs: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        candidates = [
            root / split / f"{name}.csv",
            root / f"{split}_{name}.csv",
            root / f"{name}_{split}.csv",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is not None:
            df = read_csv_safe(path)
        else:
            df = pd.DataFrame(index=range(0))
            df[ID] = pd.Series(dtype=str)
            df = df.reindex(columns=expected_table_columns(name))
        if ID not in df.columns:
            cols = expected_table_columns(name)
            df = pd.DataFrame({c: pd.Series(dtype=str if c == ID else float) for c in cols})
        df[ID] = df[ID].astype(str)
        for c in expected_table_columns(name):
            if c not in df.columns:
                df[c] = np.nan
        tabs[name] = df
    return base, tabs


def validate_train_labels(train: pd.DataFrame) -> None:
    """Safety checks on labelled training data (never called on test)."""
    if not {"PROGRESS", "PROGRESSDAY"}.issubset(train.columns):
        raise ValueError("train.csv lacks PROGRESS / PROGRESSDAY targets")
    p = train["PROGRESS"].to_numpy()
    t = train["PROGRESSDAY"].to_numpy(dtype=float)
    if not np.isin(p, [0, 1]).all():
        raise ValueError("PROGRESS must be binary 0/1")
    if not np.isfinite(t).all() or (t <= 99).any():
        raise ValueError("Expected finite PROGRESSDAY > 99 for the Day-99 landmark risk set")
