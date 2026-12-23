"""Feature-family dropout committee for domain shift, no use of target labels."""
import numpy as np
from novartis.recipes import select_usable_c3
from novartis.rankers import PolyPairRG
from horizon_rank import probit

class DropoutRank:
    def __init__(self,l2=.015):
        self.l2=l2
    def fit(self,X,t,e):
        c=select_usable_c3(X)
        self.members=[]
        groups=[("q_",),("g_",),("m_","r_","s_"),("v_","e_"),("p_",)]
        for omit in groups:
            cols=[k for k in c if not k.startswith(omit)]
            if len(cols)<10:continue
            self.members.append((cols,PolyPairRG(self.l2,.30,.15).fit(X[cols],t,e)))
        if not self.members:raise RuntimeError("No feature committee")
        return self
    def predict(self,X):
        return np.mean([probit(m.predict(X[c])) for c,m in self.members],axis=0)
