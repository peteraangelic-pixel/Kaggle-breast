"""Additive block-kernel and broader feature geometry for survival ranking."""
import numpy as np
from scipy.optimize import minimize
from novartis import native
from novartis.rankers import ScalePrep
from novartis.recipes import select_usable_c3

class GroupKernel:
    def __init__(self,l2=.015,kind="group",expanded=False):
        self.l2,self.kind,self.expanded=l2,kind,expanded
    def _gram(self,A,B):
        lin=A@B.T/max(1,A.shape[1])
        if self.kind=="global":
            return lin+.3*lin*lin
        K=np.zeros_like(lin)
        for ix in self.blocks:
            a,b=A[:,ix],B[:,ix]
            l=a@b.T/len(ix)
            if self.kind=="rbf":
                d=np.maximum((a*a).mean(1)[:,None]+(b*b).mean(1)[None,:]-2*l,0)
                K+=np.exp(-.4*d)
            else:
                K+=l+.3*l*l
        return .4*(lin+.3*lin*lin)+.6*K/len(self.blocks)
    def fit(self,X,t,e):
        if self.expanded:
            self.cols=[c for c in X if c.split("_")[0] in ("p","v","e","g","q","m","r","s","n") and X[c].nunique()>1 and (X[c].fillna(0)!=X[c].fillna(0).mode().iloc[0]).sum()>=10]
        else:
            self.cols=select_usable_c3(X)
        self.prep=ScalePrep(rank_gauss=True,flags=False,clip_q=True,zclip=3.).fit(X[self.cols])
        self.Z=self.prep.transform(X[self.cols])
        def block(c):
            p=c.split("_")[0]
            return "history" if p in ("m","r","s","n") else "physio" if p in ("v","g") else p
        names=[block(c) for c in self.cols]
        self.blocks=[np.flatnonzero(np.asarray(names)==k) for k in sorted(set(names))]
        K=self._gram(self.Z,self.Z)
        i,j=native.build_pairs(t,e)
        if len(i)<10:raise RuntimeError("Too few comparable pairs")
        obj=native.kernel_pair_fn(K,i,j,np.full(len(i),1/len(i)),True,self.l2)
        r=minimize(obj,np.zeros(len(t)),jac=True,method="L-BFGS-B",options={"maxiter":100,"maxls":25})
        if not np.isfinite(r.fun) or not np.isfinite(r.x).all():raise RuntimeError("Invalid kernel fit")
        self.coef=r.x
        return self
    def predict(self,X):
        return self._gram(self.prep.transform(X[self.cols]),self.Z)@self.coef
