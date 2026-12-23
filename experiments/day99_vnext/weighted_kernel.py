"""Domain-balanced RKHS survival ranking, using native Rust pair objectives."""
import numpy as np
from scipy.optimize import minimize
from novartis import native
from novartis.rankers import ScalePrep
from novartis.recipes import select_usable_c3

class BalancedKernel:
    def __init__(self,l2=.015,poly=.3,weight="corr",pair="plain"):
        self.l2,self.poly,self.weight,self.pair=l2,poly,weight,pair

    def gram(self,a,b):
        l=(a@b.T)/max(a.shape[1],1)
        return l+self.poly*l*l

    def fit(self,X,t,e):
        self.cols=select_usable_c3(X)
        self.prep=ScalePrep(rank_gauss=True,flags=False,clip_q=True,zclip=3.).fit(X[self.cols])
        z=self.prep.transform(X[self.cols])
        w=np.ones(z.shape[1])
        if self.weight in ("corr","super","domain"):
            c=np.nan_to_num(np.abs(np.corrcoef(z,rowvar=False)))
            w=np.maximum(1,(c>.8).sum(axis=1))**(-.5)
        if self.weight=="super":
            # Shrunk marginal concordance weights, on training labels only.
            s=native.harrell_c_many(t,e,np.ascontiguousarray(z.T))
            if s is None:raise RuntimeError("native metric unavailable")
            w*=.5+np.minimum(2.,np.abs(s-.5)/.04)
        if self.weight=="domain":
            # Non-learned shift stress: less influence from diagnosis/therapy
            # process proxies and uncertain questionnaire/ECG observations.
            w*=np.array([.5 if k.startswith(("q_","g_")) else .7 if k.startswith(("m_","r_","s_")) else 1. for k in self.cols])
        self.weights=np.sqrt(w/np.mean(w))
        self.z=z*self.weights
        k=self.gram(self.z,self.z)
        i,j=native.build_pairs(t,e)
        if len(i)<10:raise ValueError("Too few comparable pairs")
        ww=np.ones(len(i))
        if self.pair=="balanced":
            count=np.bincount(i,minlength=len(t))
            ww/=np.sqrt(np.maximum(count[i],1))
        elif self.pair=="far":
            ww*=np.maximum(np.log(np.maximum(t[j]-99,1)/np.maximum(t[i]-99,1)),.01)**.35
        elif self.pair=="near":
            ww/=np.sqrt(1+np.maximum(t[j]-t[i],0)/180.)
        ww/=ww.sum()
        obj=native.kernel_pair_fn(k,i,j,ww,True,self.l2)
        if obj is None:raise RuntimeError("Rust kernel unavailable")
        result=minimize(obj,np.zeros(len(t)),jac=True,method="L-BFGS-B",options={"maxiter":120,"maxls":30})
        if not np.isfinite(result.x).all() or not np.isfinite(result.fun):raise RuntimeError("Invalid kernel fit")
        self.coef=result.x
        return self

    def predict(self,X):
        z=self.prep.transform(X[self.cols])*self.weights
        return self.gram(z,self.z)@self.coef
