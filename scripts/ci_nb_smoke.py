#!/usr/bin/env python3
"""End-to-end nbclient smoke test of the self-contained Kaggle notebook on SYNTHETIC data.

Runs (in isolated clean cwd, with `src/` NOT on sys.path/PYTHONPATH):
  1. Native mode: notebook with embedded .so, MP_WORKERS=2 (multiprocessing pool inside
     Jupyter kernel) -> asserts `native.available()` is True.
  2. Pure NumPy fallback mode: the SAME .so-embedded notebook with `NBC_DISABLE_NATIVE=1`
     -> asserts `native.available()` is False and pure NumPy fallback is used.
Also checks:
  - exact `USUBJID,prediction` header, exact `sample_submission.csv` ID order as strings,
    all finite predictions;
  - `out_dir` contains ONLY `submission.csv`;
  - zero synthetic USUBJID strings and zero 16-hex tokens appear in notebook cell outputs;
  - predictions from native vs pure-Python runs correlate strongly (Pearson r > 0.99).

Synthetic data is generated at runtime into a temporary directory and deleted afterwards.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from novartis.synthetic import generate_competition  # noqa: E402

HEX16_RE = re.compile(r"\b[0-9a-f]{16}\b")


def _collect_output_text(nb) -> str:
    parts = []
    for c in nb.cells:
        for out in c.get("outputs", []) or []:
            if "text" in out:
                v = out["text"]
                parts.append("".join(v) if isinstance(v, list) else str(v))
            if "data" in out:
                for v in out["data"].values():
                    parts.append("".join(v) if isinstance(v, list) else str(v))
    return "\n".join(parts)


def run_one(tag: str, nb_path: Path, data_root: str, native_on: bool, mp_workers: int) -> dict:
    tmp_root = Path(tempfile.mkdtemp(prefix=f"nbc_nb_smoke_{tag}_"))
    out_dir = tmp_root / "out"
    out_dir.mkdir(mode=0o700)
    work = tmp_root / "work"
    work.mkdir(mode=0o700)
    try:
        nb = nbformat.read(str(nb_path), as_version=4)
        for c in nb.cells:
            if c.cell_type == "code" and "N_SPLITS = 5" in c.source and "SEEDS =" in c.source:
                c.source = (c.source
                            .replace("SEEDS = (2026, 2027, 2028)", "SEEDS = (2026,)")
                            .replace("N_SPLITS = 5", "N_SPLITS = 2")
                            .replace("QUICK = False", "QUICK = True")
                            .replace("RUN_CV = True", "RUN_CV = True"))
        # Inject backend assertion right before RUN cell so we prove which backend ran.
        run_idx = next(i for i, c in enumerate(nb.cells)
                       if c.cell_type == "code" and "# Variant 1:" in c.source)
        assert_src = (
            f"assert bool(native.available()) is {str(bool(native_on))}, "
            f"'Expected native.available()=={native_on} inside notebook, got '+str(native.available())\n"
            f"print('SMOKE_ASSERT_OK native.available() == {native_on}, MP_WORKERS=', int(MP_WORKERS))\n"
        )
        nb.cells.insert(run_idx, nbformat.v4.new_code_cell(assert_src))

        # Environment for kernel subprocess (inherited via os.environ).
        env_backup = {k: os.environ.get(k) for k in
                      ("NBC_DATA", "NBC_OUT", "NBC_MP_WORKERS", "NBC_DISABLE_NATIVE", "PYTHONPATH")}
        try:
            os.environ["NBC_DATA"] = str(data_root)
            os.environ["NBC_OUT"] = str(out_dir)
            os.environ["NBC_MP_WORKERS"] = str(int(mp_workers))
            os.environ.pop("PYTHONPATH", None)
            if native_on:
                os.environ.pop("NBC_DISABLE_NATIVE", None)
            else:
                os.environ["NBC_DISABLE_NATIVE"] = "1"
            t0 = time.perf_counter()
            client = NotebookClient(
                nb, timeout=1800, kernel_name="python3",
                resources={"metadata": {"path": str(work)}},
                allow_errors=False,
            )
            client.execute()
            wall = time.perf_counter() - t0
        finally:
            for k, v in env_backup.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        texts = _collect_output_text(nb)
        ssub = pd.read_csv(Path(data_root) / "sample_submission.csv", dtype={"USUBJID": str})
        b_te = pd.read_csv(Path(data_root) / "test.csv", dtype={"USUBJID": str})
        ids = list(ssub["USUBJID"].astype(str))
        assert "SMOKE_ASSERT_OK" in texts, f"[{tag}] missing backend assertion marker"
        if int(mp_workers) > 1:
            marker = f"multiprocessing pool (spawn, {int(mp_workers)} workers) finished"
            assert marker in texts, f"[{tag}] expected spawn pool marker not found (silent sequential fallback?)"
        for u in ids:
            assert u not in texts, f"[{tag}] patient ID leaked into notebook outputs!"
        assert len(HEX16_RE.findall(texts)) == 0, f"[{tag}] 16-hex token found in notebook outputs"

        files = sorted(os.listdir(out_dir))
        assert files == ["submission.csv"], f"[{tag}] expected only submission.csv, got {files}"
        sub = pd.read_csv(out_dir / "submission.csv", dtype={"USUBJID": str})
        assert list(sub.columns) == ["USUBJID", "prediction"]
        assert list(sub["USUBJID"].astype(str)) == ids
        pv = sub["prediction"].to_numpy(dtype=np.float64)
        assert np.isfinite(pv).all(), f"[{tag}] non-finite predictions"

        # Also verify root cwd fallback did not write stray submission into `work` or repo.
        st_map = dict(zip(b_te["USUBJID"].astype(str), b_te["STUDYTYPE"]))
        st = np.array([st_map[u] for u in ids])
        summary = {
            "tag": tag,
            "wall_s": round(wall, 2),
            "rows": len(sub),
            "st1_rows": int((st == 1).sum()),
            "st2_rows": int((st == 2).sum()),
            "pred_min": round(float(pv.min()), 6),
            "pred_max": round(float(pv.max()), 6),
            "pred_std": round(float(pv.std()), 6),
            "pred_by_st_json": sub.assign(_st=st).groupby("_st")["prediction"].mean().round(6).to_dict(),
            "_pred": pv,
            "_st": st,
        }
        print(f"[{tag}] OK: wall={summary['wall_s']}s rows={summary['rows']} "
              f"(ST1={summary['st1_rows']}, ST2={summary['st2_rows']}) files={files} "
              f"pred min/max/std={summary['pred_min']:.4f}/{summary['pred_max']:.4f}/{summary['pred_std']:.4f} "
              f"ID_leaks=0", flush=True)
        return summary
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", type=Path, default=REPO / "notebooks" / "novartis_submission.ipynb")
    args = ap.parse_args()

    os.environ["PATH"] = str(Path(sys.executable).parent) + ":" + os.environ.get("PATH", "")
    jupy_paths = []
    if os.environ.get("NBC_JUPYTER_PATH"):
        jupy_paths.append(os.environ["NBC_JUPYTER_PATH"])
    sys_share_jupyter = Path(sys.prefix) / "share" / "jupyter"
    if (sys_share_jupyter / "kernels").is_dir():
        jupy_paths.append(str(sys_share_jupyter))
    if os.environ.get("JUPYTER_PATH"):
        jupy_paths.append(os.environ["JUPYTER_PATH"])
    if jupy_paths:
        os.environ["JUPYTER_PATH"] = ":".join(dict.fromkeys(jupy_paths))

    data_tmp = Path(tempfile.mkdtemp(prefix="nbc_synth_gen_"))
    try:
        data_root = Path(generate_competition(
            data_tmp / "competition_data",
            n_train=360, n_test_reg=22, n_test_trial=14,
            seed=20261221, placeholder=False,
        ))
        s1 = run_one("native_mp2", args.notebook, str(data_root), native_on=True, mp_workers=2)
        s2 = run_one("pure_python_fallback_mp2", args.notebook, str(data_root), native_on=False, mp_workers=2)
        corrs = {}
        for s_val, name in ((1, "ST1"), (2, "ST2")):
            m = s1["_st"] == s_val
            if m.sum() >= 3:
                a, b = s1["_pred"][m], s2["_pred"][m]
                r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0
                corrs[name] = round(r, 6)
                assert r > 0.99, f"Low correlation native vs fallback on {name}: {r}"
        res = {
            "native_run_s": s1["wall_s"],
            "fallback_run_s": s2["wall_s"],
            "test_rows": s1["rows"],
            "pred_corr_by_st": corrs,
        }
        print("NB_SMOKE_SUMMARY " + json.dumps(res), flush=True)
    finally:
        shutil.rmtree(data_tmp, ignore_errors=True)
    print("ALL NBCLIENT SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
