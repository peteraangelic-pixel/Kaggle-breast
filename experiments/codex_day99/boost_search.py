"""Private validation of survival boosting and additive rank models.

Only Day-99 fields already allowed by the competition schema are used.
The final blend is fixed until a separate confirmatory validation.
"""
from pathlib import Path
import argparse
from multiprocessing import get_context
from itertools import product
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import model as m
from candidate import panels, rankfit, extra_risk
from finalists import predict_final
from native_backend import Native

def rank_predict(raw, groups):
    r=np.zeros_like(raw, dtype=float)
    for g in np.unique(groups):
        k=groups == g
        r[k]=(rankdata(raw[k],axis=0)-.5)/k.sum()
    return r

def additive(a,b):
    # Standardized linear terms plus low-complexity nonlinear hinges, shrunk
    # more heavily than linear terms. Derived only from fold-specific transforms.
    x,z=m.transform(a,b)
    cols=np.flatnonzero(np.std(x,axis=0)>.3)
    x1=[x];z1=[z]
    for k in cols:
        ux=np.unique(x[:,k])
        if len(ux)<6:
            continue
        for anchor in np.unique(np.quantile(x[:,k],[.25,.5,.75])):
            u=np.maximum(x[:,k]-anchor,0)
            v=np.maximum(z[:,k]-anchor,0)
            if np.std(u)>.1:
                x1.append((.45*u)[:,None])
                z1.append((.45*v)[:,None])
    return np.concatenate(x1,axis=1),np.concatenate(z1,axis=1)

def pair_fit(x,z,t,e,penalty,backend=None):
    if backend is None:
        return rankfit(x,z,t,e,penalty)
    calc=backend.pair_objective(t,e)
    def objective(beta):
        loss,g=calc(x@beta)
        return loss+.5*penalty*(beta@beta),x.T@g+penalty*beta
    res=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True)
    if not res.success: raise RuntimeError(res.message)
    return z@res.x

def variants(train,valid,t,e,groups,backend=None,quick=False):
    import xgboost as xgb
    import catboost as cb
    ph=m.Cox(t,e)
    base=predict_final(train,valid,t,e,groups)[:,-1]
    result={"v2":base}
    for panel in ("small","compact","clinical"):
        a,b=train[panel],valid[panel]
        x,z=m.transform(a,b)
        ax,az=additive(a,b)
        for p in (.08,.2,.6):
            result[f"{panel}_addcox_{p}"]=ph.ridge(ax,az,p)
            result[f"{panel}_addpair_{p}"]=pair_fit(ax,az,t,e,p,backend)
        # Native C++ training with one thread per concurrent fold; missing
        # features are fold-median imputed to suppress domain artifacts.
        y=(t-99)*np.where(e>0,1,-1)
        for depth in (2,3):
            pm={"max_depth":depth,"learning_rate":.035,"reg_lambda":8.0,
                "min_child_weight":8,"subsample":.85,"colsample_bytree":.8,
                "n_estimators":300,"objective":"survival:cox","n_jobs":1,
                "random_state":299,"tree_method":"hist","verbosity":0}
            reg=xgb.XGBRegressor(**pm).fit(x,y)
            for n in (100,200,300):
                # Raw margins increase with instantaneous risk.
                result[f"{panel}_xcox_d{depth}_{n}"]=reg.predict(z,iteration_range=(0,n),output_margin=True)
            da=xgb.DMatrix(x)
            da.set_float_info("label_lower_bound",(t-99).astype(float))
            da.set_float_info("label_upper_bound",np.where(e>0,t-99,np.inf))
            dz=xgb.DMatrix(z)
            params={"objective":"survival:aft","aft_loss_distribution":"normal","aft_loss_distribution_scale":1.5,
                    "max_depth":depth,"eta":.035,"lambda":8.,"min_child_weight":5,
                    "subsample":.85,"colsample_bytree":.8,"tree_method":"hist",
                    "nthread":1,"seed":299,"verbosity":0}
            fit=xgb.train(params,da,num_boost_round=250)
            for n in (100,250):
                result[f"{panel}_aft_d{depth}_{n}"]=-fit.predict(dz,iteration_range=(0,n),output_margin=True)
        for depth in (2,4):
            reg=cb.CatBoostRegressor(loss_function="Cox",depth=depth,iterations=300,
                learning_rate=.04,l2_leaf_reg=12,random_seed=299,thread_count=1,
                verbose=False,allow_writing_files=False)
            reg.fit(x,y)
            for n in (100,200,300):
                result[f"{panel}_cat_d{depth}_{n}"]=reg.predict(z,ntree_end=n)
    # A priori blends use a model family and panel average, keeping a substantial
    # weight on the submitted model. This limits the effect of noisy model selection.
    def mix(keys):
        return rank_predict(np.column_stack([result[k] for k in keys]),groups).mean(axis=1)
    result["additive_family"]=mix([k for k in result if "_add" in k])
    result["xcox_family"]=mix([k for k in result if "_xcox_" in k])
    result["aft_family"]=mix([k for k in result if "_aft_" in k])
    result["cat_family"]=mix([k for k in result if "_cat_" in k])
    result["boost_family"]=mix(["xcox_family","aft_family","cat_family"])
    result["v2_add"]=mix(["v2","additive_family"])
    result["v2_boost"]=mix(["v2","boost_family"])
    result["v2_all"]=mix(["v2","v2","additive_family","boost_family"])
    return result

def init(root):
    global views,times,events,backend
    base,x,k=m.load_features(root,"train")
    assert set(base.STUDYTYPE)=={2}
    views=panels(base,x,k)
    times,events=base.PROGRESSDAY.to_numpy(float),base.PROGRESS.to_numpy(float)
    backend=Native()

@threadpool_limits.wrap(limits=1)
def fold(task):
    seed,k,tr,va=task
    train={name:df.iloc[tr] for name,df in views.items()}
    valid={}
    for name,df in views.items():
        normal=df.iloc[va].copy()
        masked=normal.copy()
        for col in df.columns:
            if col.startswith("SCORE") or col in {"health","pulse"}:
                masked[col]=np.nan
        valid[name]=pd.concat([normal,masked])
    groups=np.repeat([0,1],len(va))
    all_preds=variants(train,valid,times[tr],events[tr],groups,backend)
    names=list(all_preds)
    arr=np.array(list(all_preds.values()))
    scores=backend.scores(times[va],events[va],arr[:,:len(va)])
    masked=backend.scores(times[va],events[va],arr[:,len(va):])
    return seed,k,dict(zip(names,scores)),dict(zip(names,masked))

def run(root,seeds,workers):
    started=time.perf_counter()
    init(root)
    tasks=[]
    for seed in seeds:
        cv=StratifiedKFold(5,shuffle=True,random_state=seed)
        tasks.extend((seed,k,tr,va) for k,(tr,va) in enumerate(cv.split(times,events)))
    with get_context("spawn").Pool(workers,initializer=init,initargs=(root,)) as pool:
        output=list(pool.imap_unordered(fold,tasks))
    ix=pd.MultiIndex.from_tuples([(s,k) for s,k,_,_ in output],names=["seed","fold"])
    normal=pd.DataFrame([a for _,_,a,_ in output],index=ix).sort_index()
    masked=pd.DataFrame([a for _,_,_,a in output],index=ix).sort_index()
    report=pd.DataFrame(dict(C=normal.mean(),masked_C=masked.mean(),
                         gain=normal.mean()-normal.v2.mean(),
                         wins=(normal.gt(normal.v2,axis=0)).sum()))
    print(f"{len(output)} folds, {len(report)} configurations, {time.perf_counter()-started:.1f} seconds",flush=True)
    print(report.sort_values("C",ascending=False).round(6).to_string())
    print("\nFixed family blends:")
    print(report.loc[["v2","additive_family","xcox_family","aft_family","cat_family",
          "boost_family","v2_add","v2_boost","v2_all"]].round(6).to_string())
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("--workers",type=int,default=5)
    p.add_argument("--seeds",type=int,nargs="+",default=[557,558])
    args=p.parse_args()
    run(args.data,args.seeds,args.workers)
