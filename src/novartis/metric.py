"""Official evaluation metric, implemented with NumPy only (no lifelines needed offline).

Official definition:
    Score = 0.5 * C(STUDYTYPE == 1) + 0.5 * C(STUDYTYPE == 2)
Inside each STUDYTYPE stratum:
    C == lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)
Higher ``prediction`` = higher risk of progression = shorter expected PROGRESSDAY.

Permissible pairs (i, j) inside a study stratum:
  * T_i < T_j and E_i == 1, OR
  * T_i == T_j and E_i == 1 and E_j == 0
Contribution of a permissible pair: 1.0 if r_i > r_j, 0.5 if r_i == r_j, 0.0 otherwise.
Equal-time event pairs (E_i = E_j = 1, T_i = T_j) are NOT permissible.
"""
from __future__ import annotations

import numpy as np

from . import native


def harrell_c(time, event, risk) -> float:
    """Harrell's C-index for risk scores (higher risk = earlier event).

    Uses the Rust O(n log n) Fenwick kernel via ctypes when available and
    `NBC_DISABLE_NATIVE` is unset; otherwise pure NumPy O(n^2/256) implementation.
    Returns ``nan`` when a slice has zero comparable pairs.
    """
    t = np.asarray(time, dtype=np.float64).ravel()
    e = np.asarray(event).ravel()
    r = np.asarray(risk, dtype=np.float64).ravel()
    if native.available() and t.size == e.size == r.size and t.size >= 4:
        out = native.harrell_c_many(t, np.asarray(e, dtype=np.float64), r[None, :])
        if out is not None:
            return float(out[0])
    return _harrell_c_numpy(time, event, risk)


def harrell_c_batch(time, event, risks_2d) -> np.ndarray:
    """Compute Harrell C for each row of `risks_2d` (shape (models, n))."""
    t = np.asarray(time, dtype=np.float64).ravel()
    r = np.asarray(risks_2d, dtype=np.float64)
    if native.available():
        out = native.harrell_c_many(t, np.asarray(event, dtype=np.float64), r)
        if out is not None:
            return out
    return np.asarray([_harrell_c_numpy(time, event, row) for row in r], dtype=np.float64)


def _harrell_c_numpy(time, event, risk) -> float:
    """Pure NumPy reference implementation (kept verbatim for fallback/tests)."""
    t = np.asarray(time, dtype=np.float64).ravel()
    e = np.asarray(event).ravel()
    r = np.asarray(risk, dtype=np.float64).ravel()
    if not (len(t) == len(e) == len(r)):
        raise ValueError("time, event and risk must have equal lengths")
    finite = np.isfinite(t) & np.isfinite(r)
    t, e_bool, r = t[finite], np.asarray(e[finite], dtype=bool), r[finite]

    event_idx = np.flatnonzero(e_bool)
    if event_idx.size == 0 or t.size < 2:
        return float("nan")
    t_ev, r_ev = t[event_idx], r[event_idx]

    num = 0.0
    den = 0.0
    for start in range(0, t_ev.size, 256):
        a = t_ev[start : start + 256, None]
        b = r_ev[start : start + 256, None]
        perm = (a < t[None, :]) | ((a == t[None, :]) & (~e_bool[None, :]))
        den += int(perm.sum())
        if np.any(perm):
            num += float(((b > r[None, :]) & perm).sum())
            num += 0.5 * float(((b == r[None, :]) & perm).sum())
    return float(num / den) if den > 0 else float("nan")


def domain_stratified_c(time, event, risk, study_type) -> tuple[float, dict]:
    """Mean of Harrell's C inside each STUDYTYPE present (unweighted 50/50 for types 1 and 2)."""
    st = np.asarray(study_type).ravel()
    scores: dict = {}
    for s in np.unique(st):
        mask = st == s
        scores[int(s) if float(s).is_integer() else s] = harrell_c(
            np.asarray(time)[mask], np.asarray(event)[mask], np.asarray(risk)[mask]
        )
    valid = [v for v in scores.values() if np.isfinite(v)]
    return (float(np.mean(valid)) if valid else float("nan")), scores
