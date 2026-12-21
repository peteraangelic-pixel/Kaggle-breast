"""Benchmark on invented outcomes only. Same arrays, metrics and tie semantics."""
import argparse
import ctypes as ct
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scipy.special import expit
from native_backend import Native, F64

def input_data(n, models):
    rng=np.random.default_rng(20261221)
    # exact reproducibility, including tied risk scores and censored times
    return (rng.integers(100, 2100, n).astype(float),
            rng.integers(0, 2, n).astype(float),
            rng.integers(-300,301, (models,n)).astype(float)/100.)

def py_metric(args):
    t,e,r=args
    t,e,r=t.tolist(),e.tolist(),r.tolist()
    points=pairs=0
    for a,(ta,ea,ra) in enumerate(zip(t,e,r)):
        if ea:
            for tb,eb,rb in zip(t,e,r):
                if ta<tb or (ta==tb and not eb):
                    pairs+=1
                    points+=2*(ra>rb)+(ra==rb)
    return points/(2*pairs)

def numpy_metric(args):
    t,e,r=args
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e==0))))
    return ((r[i]>r[j])+.5*(r[i]==r[j])).mean()

def timer(fn):
    a=time.perf_counter(); v=fn(); return time.perf_counter()-a,np.asarray(v)

def bench(n,models,workers):
    t,e,r=input_data(n,models)
    args=list(zip([t]*models,[e]*models,r))
    expected=np.array([numpy_metric(a) for a in args])
    print(f"n={n} models={models} python_processes={workers} rayon_threads={os.getenv('RAYON_NUM_THREADS','auto')}",flush=True)
    records={}
    # Time the identical workload; start the worker pool before measuring.
    for name,fn in [("Python loops",lambda:[py_metric(a) for a in args]),
                    ("NumPy",lambda:[numpy_metric(a) for a in args])]:
        elapsed,y=timer(fn); np.testing.assert_allclose(y,expected,rtol=0,atol=1e-14)
        records[name]=elapsed
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(abs,range(workers*2),chunksize=1)
        elapsed,y=timer(lambda:pool.map(py_metric,args))
        np.testing.assert_allclose(y,expected,rtol=0,atol=1e-14); records["Python pool warmed"]=elapsed
        elapsed,y=timer(lambda:pool.map(numpy_metric,args))
        np.testing.assert_allclose(y,expected,rtol=0,atol=1e-14); records["NumPy pool warmed"]=elapsed
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"metric.so"
        subprocess.run(["cc","-O3","-shared","-fPIC",str(Path(__file__).parent/"metric.c"),"-o",str(lib)],check=True)
        c=ct.CDLL(str(lib)).cindex_many
        c.argtypes=[ct.c_int,ct.c_int,F64,F64,F64,F64]; c.restype=None
        out=np.empty(models)
        def c_run(): c(n,models,t,e,r,out);return out.copy()
        elapsed,y=timer(c_run); np.testing.assert_allclose(y,expected,rtol=0,atol=1e-14)
        records["C quadratic FFI"]=elapsed
    native=Native(); native.scores(t,e,r)
    # Repeat short native batch several times, median to reduce measurement noise.
    tests=[timer(lambda:native.scores(t,e,r)) for _ in range(7)]
    for _,y in tests: np.testing.assert_allclose(y,expected,rtol=0,atol=1e-14)
    records["Rust Rayon FFI"]=float(np.median([s for s,_ in tests]))
    for name,elapsed in records.items(): print(f"{name:23s} {elapsed:10.6f} s  {records['Python loops']/elapsed:8.2f}x vs Python loops")
    pair=native.pair_objective(t,e)
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e==0))))
    def ref(v):
        d=v[j]-v[i]; p=expit(d)
        return np.logaddexp(0,d).mean(),(np.bincount(j,p,n)-np.bincount(i,p,n))/len(i)
    for v in [r[0],r[1]*1000,np.zeros(n)]:
        a,g=pair(v); b,h=ref(v); np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12); np.testing.assert_allclose(g,h,rtol=1e-10,atol=1e-12)
    start=time.perf_counter()
    for v in r: ref(v)
    py=time.perf_counter()-start
    start=time.perf_counter()
    for v in r: pair(v)
    rs=time.perf_counter()-start
    print(f"Pair objective (loss + gradient), NumPy/SciPy {py:.6f}s, Rust/Rayon {rs:.6f}s, speedup {py/rs:.2f}x")
    print("All numerical comparisons passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=1146); p.add_argument("--models",type=int,default=32)
    p.add_argument("--workers",type=int,default=min(9,os.cpu_count() or 1))
    a=p.parse_args()
    bench(a.n,a.models,a.workers)
