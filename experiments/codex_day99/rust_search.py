"""Run the same real-data sweep as benchmark.py using native Rust kernels.
Aggregate validation statistics only. Do not copy data or outputs to public CI."""
from pathlib import Path
from multiprocessing import get_context
import argparse
import os
import tempfile
import subprocess
import time
import pandas as pd
import benchmark as b
import native_backend as nb
from sklearn.model_selection import StratifiedKFold


def init(root,lib,backend):
    b.init(root,lib)
    if backend=="rust":
        nb.enable_search()


def main(root,backend,workers,repeats):
    start=time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        lib=str(Path(d)/"metric.so")
        subprocess.run(["cc","-O3","-shared","-fPIC",str(b.HERE/"metric.c"),"-o",lib],check=True)
        b.init(root,lib)
        tasks=[]
        for seed in range(b.m.SEED,b.m.SEED+repeats):
            folds=StratifiedKFold(5,shuffle=True,random_state=seed)
            tasks.extend((seed,k,tr,va) for k,(tr,va) in enumerate(folds.split(b.times,b.events)))
        with get_context("spawn").Pool(workers,initializer=init,initargs=(root,lib,backend)) as pool:
            result=pd.DataFrame(pool.map(b.fold,tasks)).set_index(["seed","fold"])
    print(f"backend={backend} workers={workers} folds={len(result)} models={len(result.columns)} seconds={time.perf_counter()-start:.3f}")
    print(result.mean().nlargest(8).round(8).to_string())
    # No patient-level predictions, identifiers, fitted artifacts or datasets.
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("--backend",choices=["rust","c"],default="rust")
    p.add_argument("--workers",type=int,default=min(9,os.cpu_count() or 1)); p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    main(a.data,a.backend,a.workers,a.repeats)
