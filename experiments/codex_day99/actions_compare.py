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


def classify(response):
    """Output only fixed categories; never return API text."""
    desc=response.lower()
    for markers,reason in (
        ((b"401",b"unauthorized",b"authentication failed"),"authentication rejected"),
        ((b"403",b"forbidden"),"access denied / rules acceptance"),
        ((b"404",b"not found"),"competition/archive not found"),
        ((b"429",b"too many requests"),"rate limit"),
        ((b"503",b"service unavailable"),"service unavailable"),
        ((b"ssl",b"certificate"),"TLS failure"),
        ((b"connection",b"network",b"timeout",b"resolve host"),"connection failure"),
        ((b"unrecognized arguments",b"usage:",b"no such option"),"CLI argument failure"),
        ((b"token",b"credential",b"api key",b"authenticate"),"credential configuration"),
        ((b"modulenotfound",b"importerror"),"CLI dependency failure"),
        ((b"traceback",b"error"),"CLI raised an exception")):
        if any(m in desc for m in markers):
            return reason
    return "unclassified CLI failure"


def fetch(directory):
    secret = os.environ.pop("DAY99_KAGGLE_SECRET", "").strip()
    if not secret:
        raise RuntimeError("Kaggle secret is absent")
    env = os.environ.copy()
    for name in ("KAGGLE_USERNAME","KAGGLE_KEY","KAGGLE_API_TOKEN"):
        env.pop(name,None)
    if secret.startswith('"'):
        secret=str(json.loads(secret))
    if secret.startswith("{"):
        values=json.loads(secret)
        if "username" in values and "key" in values:
            env.update(KAGGLE_USERNAME=str(values["username"]),KAGGLE_KEY=str(values["key"]))
            print("Credential mode: legacy JSON",flush=True)
        elif "token" in values or "api_token" in values:
            env["KAGGLE_API_TOKEN"]=str(values.get("token",values.get("api_token")))
            print("Credential mode: API token JSON",flush=True)
        else:
            raise RuntimeError("Unsupported credential object")
    elif secret.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"]=secret
        print("Credential mode: API token",flush=True)
    else:
        env.update(KAGGLE_USERNAME="petersharps",KAGGLE_KEY=secret)
        print("Credential mode: legacy key",flush=True)
    cfg=directory/"config"
    cfg.mkdir(mode=0o700)
    env["KAGGLE_CONFIG_DIR"]=str(cfg)
    # Offer both supported credential storage formats in the temporary directory.
    if "KAGGLE_API_TOKEN" in env:
        (cfg/"access_token").write_text(env["KAGGLE_API_TOKEN"])
    else:
        (cfg/"kaggle.json").write_text(json.dumps({"username":env["KAGGLE_USERNAME"],"key":env["KAGGLE_KEY"]}))
    env["KAGGLEHUB_CACHE"] = str(directory/"hub-cache")
    root=directory/"data"
    root.mkdir(mode=0o700)
    # The competition page itself documents kagglehub. Install it with an environment
    # free of competition credentials, then use an isolated authenticated process.
    pip=subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","kagglehub"],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=180)
    if pip.returncode==0:
        hub=subprocess.run([sys.executable,"-c",
              "import kagglehub,sys; kagglehub.competition_download('novartis-breastcancer',output_dir=sys.argv[1])",
              str(root)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
        if hub.returncode==0:
            # KaggleHub writes a documented internal .complete cache-marker folder.
            # Ignore that folder only; require the full documented data schema.
            files={p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.relative_to(root).parts[0] != ".complete"}
            if files==EXPECTED:
                print("Download status: success via KaggleHub",flush=True)
                print("Archive status: schema verified",flush=True)
                return root
            print("KaggleHub status: unexpected file list",flush=True)
        else:
            reason=classify(hub.stdout+hub.stderr)
            print("KaggleHub status:",reason,flush=True)
            if reason in ("authentication rejected","access denied / rules acceptance","rate limit"):
                raise RuntimeError("Kaggle authentication or access failure")
    else:
        print("KaggleHub status: package unavailable",flush=True)
    # Fallback to the official CLI. Never publish response contents.
    result=subprocess.run(["kaggle","competitions","download","novartis-breastcancer",
                           "-p",str(directory),"--quiet"],env=env,stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE,timeout=240)
    if result.returncode:
        print("Download status:",classify(result.stdout+result.stderr),flush=True)
        raise RuntimeError("Kaggle download failed")
    print("Download status: success via CLI",flush=True)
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
