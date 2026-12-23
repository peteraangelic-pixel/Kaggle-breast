"""Experimental unlabeled continuous-feature distribution alignment.
Only use for validation stress tests until competition rules are checked.
"""
import numpy as np
from scipy.stats import rankdata

def align(a,b,strength=.5):
    out=b.copy()
    for c in a:
        if not c.startswith(("v_","g_","q_","e_")):continue
        src=a[c].to_numpy(float);tar=b[c].to_numpy(float)
        v=np.isfinite(tar);s=src[np.isfinite(src)]
        if len(s)<50 or v.sum()<50 or len(np.unique(s))<12 or len(np.unique(tar[v]))<12:continue
        q=np.quantile(s,[.25,.5,.75]);tq=np.quantile(tar[v],[.25,.5,.75])
        scale=max(q[2]-q[0],1e-8)
        # Activate only when meaningful population shift is observed.
        shift=np.clip(np.mean(np.abs(q-tq))/scale,0,1)
        if shift<.15:continue
        u=(rankdata(tar[v])-.5)/v.sum()
        mapped=np.quantile(s,u)
        vals=tar.copy();vals[v]=(1-strength*shift)*tar[v]+strength*shift*mapped
        out[c]=vals
    return out
