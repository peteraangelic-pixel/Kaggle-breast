"""CatBoost with explicit comparable survival pairs from the Rust engine."""
import numpy as np
from novartis import native
from novartis.recipes import select_usable_c3
from horizon_rank import probit

class CatPairRank:
    def __init__(self,seed=417,max_pairs=50000):
        self.seed=seed;self.max_pairs=max_pairs
    def fit(self,X,t,e):
        from catboost import CatBoostRanker,Pool
        self.cols=select_usable_c3(X)
        z=X[self.cols].to_numpy(dtype=float)
        z=np.where(np.isfinite(z),z,np.nan)
        i,j=native.build_pairs(t,e)
        if len(i)<10:raise ValueError("Too few comparable pairs")
        rng=np.random.default_rng(self.seed)
        choose=rng.choice(len(i),min(len(i),self.max_pairs),replace=False)
        pairs=np.column_stack([i[choose],j[choose]]).astype(int)
        # Native bank has the earlier event as each pair's winner.
        pool=Pool(z,label=np.max(t)-np.asarray(t,dtype=float),group_id=np.zeros(len(t),dtype=int),pairs=pairs)
        self.model=CatBoostRanker(loss_function="PairLogit",iterations=300,depth=4,
                                  learning_rate=.035,l2_leaf_reg=12.,random_seed=self.seed,
                                  thread_count=1,verbose=False,allow_writing_files=False)
        self.model.fit(pool)
        return self
    def predict(self,X):
        z=X[self.cols].to_numpy(dtype=float)
        return self.model.predict(np.where(np.isfinite(z),z,np.nan))
