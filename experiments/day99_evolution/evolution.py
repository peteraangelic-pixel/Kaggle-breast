"""Prespecified Day99 temporal + transport ranking. No test cohort is read."""
from pathlib import Path
import argparse, time
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import unified_engine as u
from novartis import native
from horizon_rank import probit
from audit import latest

PANEL = """p_age p_meno p_stageinit p_denovo p_recurrent_logdx p_recency_rec_dx_1095
p_recency_rec_dx_365 p_meta p_loc p_metaloc1 p_metaloc2 p_metaloc3 p_metaloc4
p_metaloc5 p_metaloc6 p_nmeta p_visceral_cnt p_bone_only p_rec1 p_rec2 p_rec3
p_grade p_ther1 p_ther2 p_ther3 m_has m_endo_res m_endo_primary_res m_resp_pd
m_reas_prog m_recency_start_730 m_recency_end_1095 m_cls2_recency m_cls5_recency
m_set1_recency m_set2_recency m_set3_recency r_set1_recency s_recency_730""".split()
DYNAMIC = """v_BMI_mean v_wpct_last v_FUSED_HR_mean v_FUSED_SHOCK_mean
e_ECOG_first e_ECOG_last q_GLOBAL_RESERVE_mean q_SCORE3_mean q_SCORE4_mean""".split()
TABLES = {
    "VS": ("VSTESTDAY", ["WEIGHT","HRTRATE","SYSBP","DIABP"]),
    "ECOG": ("ECOGDAY", ["ECOG"]),
    "ECG": ("ECGDAY", ["EGHEARTRAT","QTCFTIME"]),
    "QS1": ("QSDAY", ["SCORE1","SCORE2","SCORE3"]),
    "QS2": ("QSDAY", ["SCORE4","SCORE5"]),
}

def trajectory(days, values, relative=False):
    """Fixed-time predictions from shrinkage regression; visit count is never a feature."""
    d=np.asarray(days,float); y=np.asarray(values,float)
    ok=np.isfinite(d)&np.isfinite(y)&(d>=-42)&(d<=99)
    d,y=d[ok],y[ok]
    if not len(d): return [np.nan]*4
    # Collapse repeated dates: avoid overweighting monitoring intensity.
    g=pd.DataFrame({"d":d,"y":y}).groupby("d").y.median()
    d,y=g.index.to_numpy(float),g.to_numpy(float)
    if relative:
        first=y[np.argmin(np.abs(d))]
        if first<=0:return [np.nan]*4
        y=100*(y/first-1)
    # Continuous time, robust to isolated measurements, slope shrinkage
    # equivalent to 2 weak pseudo-observations spread over the window.
    x=np.clip(d,0,99)/99
    center=np.median(y)
    if len(y)>=4:
        mad=np.median(np.abs(y-center))
        if mad>0:y=np.clip(y,center-4*mad,center+4*mad)
    xc=x-x.mean()
    beta=np.dot(xc,y-y.mean())/(np.dot(xc,xc)+.18)
    intercept=y.mean()-beta*x.mean()
    # Endpoint levels with time-weighted empirical residuals.
    resid=y-intercept-beta*x
    early=np.exp(-np.abs(x)/.25); late=np.exp(-np.abs(x-1)/.25)
    r0=np.dot(early,resid)/(early.sum()+1)
    r1=np.dot(late,resid)/(late.sum()+1)
    return [intercept+r0,intercept+beta+r1,beta+r1-r0,np.sqrt(np.mean(resid**2))]

def temporal(base,tabs,index):
    out={}
    for name,(day,cols) in TABLES.items():
        tab=tabs.get(name)
        for col in cols:
            vals=np.full((len(index),4),np.nan)
            if tab is not None and {day,col,"USUBJID"}.issubset(tab.columns):
                z=pd.DataFrame({"id":tab.USUBJID.astype(str),"d":pd.to_numeric(tab[day],errors="coerce"),
                                "y":pd.to_numeric(tab[col],errors="coerce")}).dropna()
                pos={str(k):i for i,k in enumerate(base.USUBJID)}
                for k,g in z.groupby("id",sort=False):
                    if k in pos: vals[pos[k]]=trajectory(g.d,g.y,col=="WEIGHT")
            for j,s in enumerate(("start","end","change","noise")):
                out[f"t_{col}_{s}"]=vals[:,j]
    return pd.DataFrame(out,index=index)

def feature_matrix(X,Y,temporal_on,interactions):
    cols=[c for c in PANEL + (DYNAMIC if temporal_on else []) if c in X]
    if temporal_on: cols += [c for c in X if c.startswith("t_") and not c.endswith("_noise")]
    cols=[c for c in cols if X[c].notna().mean()>=.15 and X[c].nunique(dropna=True)>1]
    prep=native.prep_fit(X[cols].to_numpy(float),True,False,True)
    if prep is None: raise RuntimeError("native preparation failed")
    A=native.prep_transform(prep,X[cols].to_numpy(float),3.)
    B=native.prep_transform(prep,Y[cols].to_numpy(float),3.)
    if A.shape[1]!=len(cols) or not np.isfinite(A).all() or not np.isfinite(B).all():
        raise RuntimeError("invalid design")
    # Normalize feature families rather than letting redundant columns dominate.
    family=np.array(["clinical" if c.startswith("p_") else
                    "history" if c.startswith(("m_","r_","s_")) else
                    "dynamic" if not c.startswith("t_") else
                    "change" if c.endswith("_change") else "level" for c in cols])
    for f in set(family):
        k=family==f; scale=np.sqrt(max(1,k.sum()/8))
        A[:,k]/=scale;B[:,k]/=scale
    if interactions:
        # Partial pooling: a shared risk function plus strongly shrunk
        # deviations for de novo/recurrent disease and metastatic burden.
        originalA,originalB=A,B
        for c in ("p_denovo","p_visceral_cnt"):
            if c in cols:
                j=cols.index(c)
                za=np.clip(originalA[:,j],-1,1)[:,None]
                zb=np.clip(originalB[:,j],-1,1)[:,None]
                A=np.column_stack([A,.35*originalA*za])
                B=np.column_stack([B,.35*originalB*zb])
    return np.ascontiguousarray(A),np.ascontiguousarray(B)

def rank_fit(A,B,t,e,env,l2,robust):
    i,j=native.build_pairs(t,e)
    if len(i)<20:raise RuntimeError("too few pairs")
    all_obj=native.pair_vec_fn(len(t),i,j)
    objs=[]
    if robust:
        # Group-balanced loss over within-environment and cross-environment pairs.
        # Each partition covers all comparable pairs; no data from validation.
        for g in env:
            code=g[i].astype(int)+g[j].astype(int)
            for k in (0,1,2):
                mask=code==k
                if mask.sum()>=100:objs.append(native.pair_vec_fn(len(t),i[mask],j[mask]))
    def fun(w):
        s=A@w
        loss,grad=all_obj(s)
        if objs:
            vals=[obj(s) for obj in objs]
            ls=np.asarray([v[0] for v in vals])
            # Smooth worst-case loss, mixed with average pair loss.
            kappa=8.
            p=np.exp(kappa*ls-logsumexp(kappa*ls))
            worst=(logsumexp(kappa*ls)-np.log(len(ls)))/kappa
            grad=.55*grad+.45*(p@np.vstack([v[1] for v in vals]))
            loss=.55*loss+.45*worst
        return float(loss+.5*l2*np.dot(w,w)), A.T@grad+l2*w
    opt=minimize(fun,np.zeros(A.shape[1]),jac=True,method="L-BFGS-B",
                 options={"maxiter":100,"ftol":1e-10,"gtol":1e-6})
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():raise RuntimeError("invalid fit")
    return B@opt.x

def init(root):
    global views,t,e,groups,features
    b,views=u.load_views(root,"train")
    assert set(b.STUDYTYPE)=={2}
    pb,tabs=u.load_split(root,"train")
    assert np.array_equal(pb.USUBJID.astype(str),b.index.astype(str))
    x=latest(views["bio"],pb,tabs)
    features=pd.concat([x,temporal(pb,tabs,x.index)],axis=1)
    t=b.PROGRESSDAY.to_numpy(float); e=b.PROGRESS.to_numpy(int)
    z=views["own"]["core"]
    groups=[(z.stage_IV_initial.fillna(0)>0).to_numpy(),
            (z.log_dx.fillna(z.log_dx.median())>z.log_dx.median()).to_numpy()]
    assert native.available()
    native.set_num_threads(1)

def subset(ix):
    return {"own":{name:a.iloc[ix] for name,a in views["own"].items()},
            "bio":views["bio"].iloc[ix],"moh":views["moh"].iloc[ix]}

@threadpool_limits.wrap(limits=1)
def fold(task):
    tr,va=task
    assert not np.intersect1d(tr,va).size
    a,b=subset(tr),subset(va);tt,ee=t[tr],e[tr];g=np.zeros(len(va),int)
    refit,bagged=u.fit_all(a,b,tt,ee,g,workers=1,bag=("bio",))
    reg=u.blends(bagged,g)["registry"]; proxy=u.blends(refit,g)["trial"]
    X,Y=features.iloc[tr],features.iloc[va]
    env=[groups[0][tr], (X.p_logdx.fillna(X.p_logdx.median())>X.p_logdx.median()).to_numpy()]
    preds={}
    for temporal_on,interactions,name in [(False,False,"static"),(True,False,"long"),(True,True,"pooled")]:
        A,B=feature_matrix(X,Y,temporal_on,interactions)
        for robust in (False,True):
            pred=rank_fit(A,B,tt,ee,env,.04,robust)
            preds[name+("_robust" if robust else "_mean")]=probit(pred)
    preds["ensemble"]=np.mean([preds[k] for k in ("static_robust","long_robust","pooled_robust")],axis=0)
    risks={"current_registry":reg,"current_trial_proxy":proxy}
    for k,p in preds.items():
        risks[k+"_raw"]=p
        risks[k+"_registry25"]=.75*probit(reg)+.25*p
        risks[k+"_trial25"]=.75*probit(proxy)+.25*p
    scores=native.harrell_c_many(t[va],e[va],np.array(list(risks.values())))
    assert np.isfinite(scores).all()
    return dict(zip(risks,scores))

def main(root,workers,grouped):
    start=time.monotonic();init(root)
    if grouped:
        tasks=[(np.flatnonzero(g),np.flatnonzero(~g)) for mask in groups for g in (mask,~mask)]
    else:
        tasks=[(tr,va) for s in (2401,2402) for tr,va in StratifiedKFold(5,shuffle=True,random_state=s).split(t,e)]
    rows=[]
    with get_context("spawn").Pool(min(workers,len(tasks)),initializer=init,initargs=(root,)) as p:
        for r in p.imap_unordered(fold,tasks):
            rows.append(r);print(f"Completed {len(rows)}/{len(tasks)}",flush=True)
    df=pd.DataFrame(rows)
    for name in df:
        base="current_trial_proxy" if ("trial" in name or name.endswith("_raw")) else "current_registry"
        d=df[name]-df[base]
        print(f"RESULT {name} C={df[name].mean():.6f} delta={d.mean():+.6f} wins={(d>0).sum()}/{len(d)}")
    print(f"ELAPSED {time.monotonic()-start:.1f}s")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--grouped",action="store_true");a=p.parse_args();main(a.data.resolve(),a.workers,a.grouped)
