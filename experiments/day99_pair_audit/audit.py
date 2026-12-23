"""Paired comparison on labelled registry only. No competition submission."""
from multiprocessing import get_context
from pathlib import Path
import argparse, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import unified_engine as u
from cat_pair import CatPairRank
from horizon_rank import probit

def latest(X,base,tabs):
    z=X.copy()
    ids=base.USUBJID.astype(str)
    for table,day,category,cols in [
        ("PriorMED","PTMEDSTARTDAY","PTMEDNAM",["m_cls2_recency","m_cls5_recency"]),
        ("PriorMED","PTMEDSTARTDAY","PTMEDSET",["m_set1_recency","m_set2_recency","m_set3_recency"]),
        ("PriorRAD","RADIOSTARTDAY","RADIOSET",["r_set1_recency"])]:
        df=tabs[table]
        for col in cols:
            k=int(col.split("_")[1][-1])
            d=pd.to_numeric(df[day],errors="coerce")
            ok=(pd.to_numeric(df[category],errors="coerce")==k)&(d<=99)
            recent=d.where(ok).groupby(df.USUBJID.astype(str)).max()
            z[col]=(1/(1+(-ids.map(recent)).clip(lower=0)/730.)).fillna(0.).to_numpy()
    return z

def init(root):
    global views,t,e,groups,updated,changed
    b,views=u.load_views(root,"train")
    assert set(b.STUDYTYPE)=={2}
    pb,tabs=u.load_split(root,"train")
    assert np.array_equal(pb.USUBJID.astype(str),b.index.astype(str))
    updated=latest(views["bio"],pb,tabs)
    changed=(~np.isclose(updated.to_numpy(),views["bio"].to_numpy(),equal_nan=True)).any(axis=1).mean()
    t=b.PROGRESSDAY.to_numpy(float)
    e=b.PROGRESS.to_numpy(int)
    x=views["own"]["core"]
    groups=[(x.stage_IV_initial.fillna(0)>0).to_numpy(),
            (x.log_dx.fillna(x.log_dx.median())>x.log_dx.median()).to_numpy()]
    assert u.native.available()
    u.native.set_num_threads(1)

def subset(ix):
    return {"own":{name:a.iloc[ix] for name,a in views["own"].items()},
            "bio":views["bio"].iloc[ix],"moh":views["moh"].iloc[ix]}

@threadpool_limits.wrap(limits=1)
def fold(task):
    tr,va=task
    assert not np.intersect1d(tr,va).size
    a,b=subset(tr),subset(va)
    tt,ee=t[tr],e[tr]
    g=np.zeros(len(va),int)
    refit,bagged=u.fit_all(a,b,tt,ee,g,workers=1,bag=("bio",))
    reg=u.blends(bagged,g)["registry"]
    proxy=u.blends(refit,g)["trial"]
    cat=CatPairRank().fit(a["bio"],tt,ee).predict(b["bio"])
    recent=u.BioProbitRecipe(quick=False).fit(updated.iloc[tr],tt,ee).predict(updated.iloc[va])
    alt=u.blends(dict(refit,bio=u.ranks(recent,g,True)),g)["trial"]
    # Fixed low-dimensional panel to test independence from visit recording.
    cols=[c for c in a["bio"] if c.startswith("p_") and "_x_" not in c and c not in ("p_prior_max_recency","p_prior_mean_recency","p_hist_days","p_log_hist_days")]
    cols+=["e_ECOG_first","e_ECOG_last","v_wpct_last","v_BMI_mean","m_endo_res","m_has"]
    small=u.BioProbitRecipe(quick=False).fit(updated.iloc[tr][cols],tt,ee).predict(updated.iloc[va][cols])
    risks={"reg_cat20":(reg,.8*probit(reg)+.2*probit(cat)),
           "proxy_cat20":(proxy,.8*probit(proxy)+.2*probit(cat)),
           "proxy_latest":(proxy,alt),
           "proxy_compact":(proxy,small),
           "proxy_compact25":(proxy,.75*probit(proxy)+.25*probit(small))}
    i,j=u.native.build_pairs(t[va],e[va])
    out={}
    for name,(old,new) in risks.items():
        scores=u.native.harrell_c_many(t[va],e[va],np.array([old,new]))
        assert np.isfinite(scores).all()
        delta=.5*(np.sign(new[i]-new[j])-np.sign(old[i]-old[j]))
        assert abs(delta.mean()-(scores[1]-scores[0]))<1e-8
        out[name]=[scores[1],delta.mean(),float(scores[1]>scores[0]),np.mean(delta!=0),
                   np.maximum(delta,0).mean(),np.maximum(-delta,0).mean()]
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--grouped",action="store_true")
    args=p.parse_args()
    start=time.monotonic()
    init(args.data)
    print(f"HISTORY changed_fraction={changed:.6f}",flush=True)
    if args.grouped:
        tasks=[(np.flatnonzero(g),np.flatnonzero(~g)) for mask in groups for g in (mask,~mask)]
    else:
        tasks=list(StratifiedKFold(5,shuffle=True,random_state=2041).split(t,e))
    with get_context("spawn").Pool(args.workers,initializer=init,initargs=(args.data,)) as pool:
        results=pool.map(fold,tasks)
    for name in results[0]:
        rows=np.array([r[name] for r in results])
        c,d,_,ch,helped,hurt=rows.mean(axis=0)
        wins=int(rows[:,2].sum())
        print(f"RESULT {name} C={c:.6f} delta={d:+.6f} wins={wins}/{len(rows)} changed={ch:.6f} helped={helped:.6f} hurt={hurt:.6f}")
    print(f"ELAPSED {time.monotonic()-start:.1f}s")
