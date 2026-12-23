"""Fresh outer folds comparing actual Unified inference with novel nested blend.
No patient-level outputs. All selection happens strictly inside outer training.
"""
import argparse,time
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import unified_engine as u
from nested_stack import fit_predict
from group_kernel import GroupKernel
from cat_pair import CatPairRank
from horizon_rank import probit

def init(root):
    global views,t,e,groups
    b,views=u.load_views(root,"train")
    assert set(b.STUDYTYPE)=={2}
    t=b.PROGRESSDAY.to_numpy(float);e=b.PROGRESS.to_numpy(int)
    x=views["own"]["core"]
    groups=[(x.stage_IV_initial.fillna(0)>0).to_numpy(),(x.log_dx.fillna(x.log_dx.median())>x.log_dx.median()).to_numpy()]
    assert u.native.available()
    u.native.set_num_threads(1)

def subset(ix):
    return {"own":{name:a.iloc[ix] for name,a in views["own"].items()},"bio":views["bio"].iloc[ix],"moh":views["moh"].iloc[ix]}

@threadpool_limits.wrap(limits=1)
def fold(task):
    name,tr,va=task
    assert not np.intersect1d(tr,va).size
    a,b=subset(tr),subset(va);tt,ee=t[tr],e[tr];g=np.zeros(len(va),int)
    refit,bagged=u.fit_all(a,b,tt,ee,g,workers=1,bag=("bio",))
    registry=u.blends(bagged,g)["registry"]
    trial=u.blends(refit,g)["trial"]
    _,stack=fit_predict(a["bio"],b["bio"],tt,ee)
    block=GroupKernel(.015,"group",False).fit(a["bio"],tt,ee).predict(b["bio"])
    cat=CatPairRank().fit(a["bio"],tt,ee).predict(b["bio"])
    risks={"current_registry":registry,"current_trial_proxy":trial,
           "stack20_registry":.8*probit(registry)+.2*probit(stack),
           "stack20_trial_proxy":.8*probit(trial)+.2*probit(stack),
           "block20_registry":.8*probit(registry)+.2*probit(block),
           "block20_trial_proxy":.8*probit(trial)+.2*probit(block),
           "cat20_registry":.8*probit(registry)+.2*probit(cat),
           "cat20_trial_proxy":.8*probit(trial)+.2*probit(cat),
           "bio_registry":u.blends(bagged,g)["bio"]}
    scores=u.native.harrell_c_many(t[va],e[va],np.array(list(risks.values())))
    assert scores is not None and np.isfinite(scores).all()
    return name,dict(zip(risks,scores))

def main(root,workers,grouped):
    start=time.monotonic();init(root)
    if grouped:
        tasks=[]
        for i,g in enumerate(groups):
            tasks.extend([(f"g{i}a",np.flatnonzero(g),np.flatnonzero(~g)),(f"g{i}b",np.flatnonzero(~g),np.flatnonzero(g))])
    else:
        tasks=[(f"{s}-{i}",tr,va) for s in (1801,1802) for i,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s).split(t,e))]
    outcomes=[]
    with get_context("spawn").Pool(min(workers,len(tasks)),initializer=init,initargs=(root,)) as p:
        for r in p.imap_unordered(fold,tasks):
            outcomes.append(r);print(f"Completed {len(outcomes)}/{len(tasks)}",flush=True)
    import pandas as pd
    df=pd.DataFrame(dict(outcomes)).T
    for name in df:
        base="current_trial_proxy" if "trial" in name else "current_registry"
        d=df[name]-df[base]
        print(f"RESULT {name} C={df[name].mean():.6f} delta={d.mean():+.6f} wins={(d>0).sum()}/{len(d)}")
    print(f"ELAPSED {time.monotonic()-start:.1f}s")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--workers",type=int,default=2);p.add_argument("--grouped",action="store_true");a=p.parse_args();main(a.data.resolve(),a.workers,a.grouped)
