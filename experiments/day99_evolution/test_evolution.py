"""Synthetic-only tests for the new model and native FFI."""
import numpy as np
import pandas as pd
from evolution import trajectory, feature_matrix, rank_fit
from novartis import native

assert native.available()
native.set_num_threads(1)
assert np.allclose(trajectory([0,44,90],[10,12,15]),trajectory([0,44,90,120],[10,12,15,1000]))
assert trajectory([0,44,90],[10,12,15])[2]>0
assert trajectory([0,44,90],[15,12,10])[2]<0
assert np.isnan(trajectory([100],[1])).all()
assert np.allclose(trajectory([0,0,44,90],[10,10,12,15]),trajectory([0,44,90],[10,12,15]))
assert trajectory([0],[20])[2]==0
rng=np.random.default_rng(42)
n=120
X=pd.DataFrame({"p_age":rng.normal(size=n),"p_denovo":rng.integers(0,2,n),
                "p_visceral_cnt":rng.integers(0,3,n),"t_ECOG_end":rng.normal(size=n)})
Y=X.copy()
A,B=feature_matrix(X,Y,True,True)
t=100-10*X.p_age.to_numpy()
e=np.ones(n,int)
r=rank_fit(A,B,t,e,[X.p_denovo.to_numpy(bool)],.04,True)
assert native.harrell_c_many(t,e,r[None,:])[0]>.90
# Native objective derivative consistency for the robust objective's primitive.
i,j=native.build_pairs(t,e)
obj=native.pair_vec_fn(n,i,j)
v=rng.normal(size=n); d=rng.normal(size=n)
l,g=obj(v)
eps=1e-5
assert abs((obj(v+eps*d)[0]-obj(v-eps*d)[0])/(2*eps)-g@d)<1e-7
print("Evolution synthetic native and trajectory tests passed")
