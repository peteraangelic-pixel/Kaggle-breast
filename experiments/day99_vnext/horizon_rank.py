"""Fold-local multi-horizon IPCW risk models. No outcome or test-data exports."""
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from novartis.rankers import ScalePrep
from novartis.recipes import select_usable_c3

def probit(x):
    return norm.ppf(rankdata(x)/(len(x)+1))

def censor_weights(t,e,h):
    """Censor KM fit on training observations only; left limits for events."""
    t,e=np.asarray(t,float),np.asarray(e,int)
    u, inv, counts=np.unique(t,return_inverse=True,return_counts=True)
    at_risk=len(t)-np.r_[0,np.cumsum(counts[:-1])]
    cens=np.bincount(inv,weights=1-e,minlength=len(u))
    surv=np.cumprod(1-cens/at_risk)
    prev=np.r_[1.,surv[:-1]]
    g_h=np.r_[1.,surv][np.searchsorted(u,h,side="right")]
    pos=(e==1)&(t<=h); neg=t>h
    valid=pos|neg
    w=np.where(pos,1/np.maximum(prev[inv],.15),1/max(g_h,.15))
    return valid,pos.astype(int),w

class HorizonRank:
    """IPCW logistic heads, shared feature geometry, rank aggregation."""
    def __init__(self, mode="ridge", penalty=.15, geometry="bio", horizons=(180,365,730,1095,1460)):
        self.mode,self.penalty,self.geometry,self.horizons=mode,penalty,geometry,horizons

    def transform(self,X,fit=False):
        if fit:
            self.cols=select_usable_c3(X)
            if self.geometry=="stable":
                self.cols=[c for c in self.cols if not c.startswith(("q_","g_")) and X[c].notna().mean()>.55]
            self.prep=ScalePrep(rank_gauss=True,flags=False,clip_q=True,zclip=3.).fit(X[self.cols])
        z=self.prep.transform(X[self.cols])
        if fit:
            # Reduce duplication of highly correlated engineered transforms.
            c=np.abs(np.corrcoef(z,rowvar=False))
            c=np.nan_to_num(c)
            self.weight=np.maximum(1,(c>.8).sum(axis=1))**(-.35)
        z=z*self.weight
        if self.mode=="spline":
            if fit:
                self.indices=[i for i,c in enumerate(self.cols) if X[c].nunique()>10]
                if self.indices:
                    self.sp=SplineTransformer(n_knots=3,degree=2,include_bias=False).fit(z[:,self.indices])
                    sp=self.sp.transform(z[:,self.indices])
                    self.mu=sp.mean(axis=0);self.sd=np.maximum(sp.std(axis=0),.1)
            if self.indices:
                sp=(self.sp.transform(z[:,self.indices])-self.mu)/self.sd
                z=np.hstack([z,.35*sp])
        return np.nan_to_num(z)

    def fit(self,X,t,e):
        z=self.transform(X,True)
        self.heads=[]
        for h in self.horizons:
            valid,y,w=censor_weights(t,e,h)
            if min(np.bincount(y[valid],minlength=2))<20:continue
            clf=LogisticRegression(C=self.penalty,max_iter=250,solver="lbfgs")
            clf.fit(z[valid],y[valid],sample_weight=w[valid])
            self.heads.append(clf)
        if not self.heads:raise RuntimeError("No valid horizon")
        return self

    def predict(self,X):
        z=self.transform(X)
        return np.mean([probit(m.decision_function(z)) for m in self.heads],axis=0)
