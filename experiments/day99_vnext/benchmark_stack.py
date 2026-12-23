"""Paired screening and frozen confirmation; aggregate results only."""
import os,time,argparse
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from novartis.data import load_split
from novartis.recipes import fe_compact155,select_usable_c3
from novartis.rankers import PolyPairRG,CoxBreslowRG,SplinePairM,PairElasticNetM
from novartis import native
from horizon_rank import probit
from nested_stack import fit_predict
def init(root):
    global X,t,e,groups
    b,tabs=load_split(root,"train")
    X=fe_compact155(b,tabs);t=b.PROGRESSDAY.to_numpy(float);e=b.PROGRESS.to_numpy(int)
    groups=[b.STAGEINIT.eq(8).to_numpy(), (-b.STAGEINITDAY).fillna(0).to_numpy()>np.nanmedian(-b.STAGEINITDAY)]
    assert native.available(),"Rust FFI required"
    native.set_num_threads(1)

@threadpool_limits.wrap(limits=1)
def fold(task):
    name,tr,va=task
    assert not np.intersect1d(tr,va).size
    a,b=X.iloc[tr],X.iloc[va];tt,ee=t[tr],e[tr]
    base,stack=fit_predict(a,b,tt,ee)
    risk={"bio5":base,"stack":stack,"stack_half":.5*probit(base)+.5*probit(stack)}
    vals=native.harrell_c_many(t[va],e[va],np.array(list(risk.values())))
    assert vals is not None and np.isfinite(vals).all()
    return name,dict(zip(risk,vals))
def run(root,seed,workers,grouped):
    start=time.monotonic();init(root)
    if grouped:
        tasks=[]
        for k,g in enumerate(groups):
            tasks.extend([(f"g{k}a",np.flatnonzero(g),np.flatnonzero(~g)),(f"g{k}b",np.flatnonzero(~g),np.flatnonzero(g))])
    else:
        tasks=[(f"{s}-{i}",tr,va) for s in seed for i,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s).split(t,e))]
    with get_context("spawn").Pool(min(workers,len(tasks)),initializer=init,initargs=(root,)) as p:
        results=[]
        for item in p.imap_unordered(fold,tasks):
            results.append(item);print("Completed",len(results),"/",len(tasks),flush=True)
    import pandas as pd
    df=pd.DataFrame(dict(results)).T
    d=df.sub(df.bio5,axis=0)
    print("Seconds:",round(time.monotonic()-start,1))
    print(pd.DataFrame({"C":df.mean(),"delta":d.mean(),"wins":(d>0).sum(),"worst":d.min()}).sort_values("C",ascending=False).round(6).to_string())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("--seed",type=int,nargs="+",default=[1703,1704]);p.add_argument("--workers",type=int,default=5);p.add_argument("--grouped",action="store_true");a=p.parse_args();run(a.data.resolve(),a.seed,a.workers,a.grouped)
