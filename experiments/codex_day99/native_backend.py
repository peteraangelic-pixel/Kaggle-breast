"""Rust/Rayon acceleration for local search; no network or data export."""
from pathlib import Path
import ctypes as ct
import os
import numpy as np

F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
U32 = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
DEFAULT = Path(__file__).parent / "target/release/libday99_native.so"

class Native:
    def __init__(self, path=DEFAULT):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.day99_metric.argtypes = [ct.c_size_t, ct.c_size_t, F64, F64, F64, F64]
        self.lib.day99_metric.restype = None
        self.lib.day99_pair.argtypes = [ct.c_size_t, ct.c_size_t, F64, U32, U32, F64]
        self.lib.day99_pair.restype = ct.c_double

    def scores(self,t,e,risks):
        t,e,r = [np.ascontiguousarray(v,dtype=np.float64) for v in (t,e,risks)]
        if (t.ndim != 1 or e.shape != t.shape or len(t)==0 or r.ndim!=2
            or r.shape[1]!=len(t) or not np.isfinite(t).all() or not np.isin(e,[0.,1.]).all()
            or not np.isfinite(r).all()):
            raise ValueError("Invalid metric inputs")
        result = np.empty(len(r))
        self.lib.day99_metric(len(t),len(r),t,e,r,result)
        return result

    def pair_objective(self,t,e):
        t,e = np.asarray(t),np.asarray(e)
        if t.ndim!=1 or e.shape!=t.shape or not np.isfinite(t).all() or not np.isin(e,[0,1]).all() or len(t)>=2**32:
            raise ValueError("Invalid survival inputs")
        i,j = np.nonzero((e[:,None]==1) & ((t[:,None]<t)|((t[:,None]==t)&(e==0))))
        if not len(i):
            raise ValueError("No comparable pairs")
        i,j = [np.ascontiguousarray(a,dtype=np.uint32) for a in (i,j)]
        def objective(v):
            v=np.ascontiguousarray(v,dtype=np.float64)
            if v.shape!=t.shape or not np.isfinite(v).all():
                raise ValueError("Invalid risk input")
            g=np.empty(len(v))
            loss=self.lib.day99_pair(len(v),len(i),v,i,j,g)
            return loss,g
        return objective


def enable_search():
    """Only call inside worker processes with RAYON_NUM_THREADS=1, or run one
    Python process with several Rayon threads. Never fork a live Rayon pool."""
    import benchmark as b
    import candidate
    from scipy.optimize import minimize
    native=Native(os.environ.get("DAY99_RUST_LIB",DEFAULT))
    def measure(t,e,risks):
        x=native.scores(t,e,list(risks.values()))
        if not np.isfinite(x).all():
            raise ValueError("No comparable pairs")
        return dict(zip(risks,x))
    def fit(x,z,t,e,penalty):
        calculate=native.pair_objective(t,e)
        def objective(beta):
            loss,g=calculate(x@beta)
            return loss+.5*penalty*(beta@beta),x.T@g+penalty*beta
        res=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
        if not res.success: raise RuntimeError(res.message)
        return z@res.x
    b.measure=measure
    b.rankfit=fit
    candidate.rankfit=fit
