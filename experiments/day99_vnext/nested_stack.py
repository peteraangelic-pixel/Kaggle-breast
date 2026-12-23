"""Conservative nested learning of blend weights via Rust/Rayon C-index."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from novartis import native
from novartis.rankers import PolyPairRG,CoxBreslowRG,SplinePairM,PairElasticNetM
from novartis.recipes import select_usable_c3
from horizon_rank import probit

PRIOR=np.array([.26,.16,.10,.08,.10,.0,.0])/.70
def members():
    return [PolyPairRG(.015,.30,0.),PolyPairRG(.015,.30,.35),SplinePairM(2.),
            PairElasticNetM(l1=.002,l2=3.),CoxBreslowRG(l2=1.5),
            PolyPairRG(.06,.3,0.),CoxBreslowRG(l2=.15,rank_gauss=True)]
def predictions(a,b,t,e):
    c=select_usable_c3(a)
    return np.array([probit(m.fit(a[c],t,e).predict(b[c])) for m in members()])
def choose(parts,labels,seed=10):
    rng=np.random.default_rng(seed)
    q=np.maximum(PRIOR,.025);q/=q.sum()
    ws=np.vstack([PRIOR,rng.dirichlet(q*12,768),rng.dirichlet(q*35,768)])
    # Keep weights near validated prior; strong shrinkage guards noisy inner CV.
    ws=.6*PRIOR+.4*ws
    vals=[]
    for p,(t,e) in zip(parts,labels):
        risk=ws@p
        vals.append(native.harrell_c_many(t,e,risk))
    scores=np.array(vals)
    target=scores.mean(0)-.5*scores.std(0)-.002*np.sum((ws-PRIOR)**2,axis=1)
    return ws[np.argmax(target)]
def fit_predict(a,b,t,e):
    cv=StratifiedKFold(3,shuffle=True,random_state=2027)
    parts=[];labels=[]
    for tr,va in cv.split(t,e):
        parts.append(predictions(a.iloc[tr],a.iloc[va],t[tr],e[tr]));labels.append((t[va],e[va]))
    w=choose(parts,labels)
    p=predictions(a,b,t,e)
    return PRIOR@p,w@p
