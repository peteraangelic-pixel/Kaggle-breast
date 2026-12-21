"""Repeat the 77-configuration benchmark with C and Rust on the same folds.

Optional Kaggle download is confined to a temporary directory, never logs
credentials, raw data, predictions or models, and never uploads artifacts.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import re
import sys
import tempfile
import time
import zipfile
import numpy as np
from rust_search import main

EXPECTED = {"train.csv","test.csv","sample_submission.csv"} | {
    f"{split}/{table}.csv" for split in ("train","test")
    for table in ("VS","ECG","ECOG","QS1","QS2","PriorMED","PriorRAD","PriorSUR")}


def fetch(directory):
    secret = os.environ.pop("DAY99_KAGGLE_SECRET", "").strip()
    if not secret:
        raise RuntimeError("Kaggle secret is absent")
    env = os.environ.copy()
    # Prevent any ambient Kaggle credentials from taking precedence.
    for name in ("KAGGLE_USERNAME","KAGGLE_KEY","KAGGLE_API_TOKEN"):
        env.pop(name,None)
    if secret.startswith("{"):
        values=json.loads(secret)
        if "username" in values and "key" in values:
            env.update(KAGGLE_USERNAME=str(values["username"]),KAGGLE_KEY=str(values["key"]))
        elif "token" in values:
            env["KAGGLE_API_TOKEN"]=str(values["token"])
        else:
            raise RuntimeError("Unsupported credential object")
    elif secret.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"]=secret
    else:
        env.update(KAGGLE_USERNAME="petersharps",KAGGLE_KEY=secret)
    cfg=directory/"config"
    cfg.mkdir(mode=0o700)
    env["KAGGLE_CONFIG_DIR"]=str(cfg)
    # Do not expose secrets or server error payloads even if the request fails.
    result=subprocess.run(["kaggle","competitions","download","novartis-breastcancer",
                           "-p",str(directory),"--quiet"],env=env,stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE,timeout=240)
    if result.returncode:
        # Fixed diagnostic categories only; never output the CLI response.
        desc=(result.stdout+result.stderr).lower()
        reason="unknown CLI failure"
        if b"401" in desc or b"unauthorized" in desc: reason="authentication rejected"
        elif b"403" in desc or b"forbidden" in desc: reason="access denied / rules acceptance"
        elif b"404" in desc or b"not found" in desc: reason="competition/archive not found"
        elif b"unrecognized arguments" in desc or b"usage:" in desc: reason="CLI argument failure"
        elif b"token" in desc or b"credential" in desc: reason="credential configuration"
        print("Download status:",reason,flush=True)
        raise RuntimeError("Kaggle download failed")
    print("Download status: success",flush=True)
    root=directory/"data"
    root.mkdir(mode=0o700)
    archives=list(directory.glob("*.zip"))
    if len(archives)!=1:
        print("Archive status: expected a single zip",flush=True)
        raise RuntimeError("Unexpected downloads")
    with zipfile.ZipFile(archives[0]) as z:
        if set(z.namelist())!=EXPECTED or len(z.namelist())!=len(EXPECTED):
            print("Archive status: unexpected file list",flush=True)
            raise RuntimeError("Unexpected archive schema")
        z.extractall(root)
    print("Archive status: schema verified",flush=True)
    return root


def compare(root,workers,repeats):
    results={}
    for backend in ("c","rust"):
        start=time.perf_counter()
        # Even unexpected diagnostics from the training code remain out of public logs.
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            results[backend]=main(root,backend,workers,repeats)
        elapsed=time.perf_counter()-start
        print(f"backend={backend} workers={workers} folds={len(results[backend])} configurations={len(results[backend].columns)} elapsed={elapsed:.3f}s",flush=True)
        if backend=="c":
            c_elapsed=elapsed
        else:
            print(f"Full sweep speedup: {c_elapsed/elapsed:.3f}x")
    a,b=results["c"],results["rust"]
    assert a.index.equals(b.index) and a.columns.equals(b.columns)
    delta=float(np.max(np.abs(a.to_numpy()-b.to_numpy())))
    print(f"Maximum absolute C-index difference: {delta:.9g}")
    if delta>0.0001:
        raise RuntimeError("Numerical mismatch across backends")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--repeats",type=int,default=1)
    args=p.parse_args()
    if args.data:
        compare(args.data,args.workers,args.repeats)
    else:
        # Keep restrictive file permissions throughout the download/training.
        os.umask(0o077)
        with tempfile.TemporaryDirectory(prefix="day99-kaggle-") as tmp:
            try:
                data=fetch(Path(tmp))
                child=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--data",str(data),
                                      "--workers",str(args.workers),"--repeats",str(args.repeats)],
                                     stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=900)
                pattern=re.compile(r"(backend=(?:c|rust) workers=\d+ folds=\d+ configurations=\d+ elapsed=\d+\.\d+s|Full sweep speedup: \d+\.\d+x|Maximum absolute C-index difference: [0-9.e+-]+)")
                for line in child.stdout.splitlines():
                    if pattern.fullmatch(line): print(line,flush=True)
                if child.returncode: raise RuntimeError("Protected comparison failed")
            except Exception:
                # Do not print arbitrary error objects from authenticated downloads or input rows.
                print("Protected Kaggle benchmark failed. No private diagnostic data was logged.")
                raise SystemExit(1) from None
