"""Offline agreement between the selected variant and exported notebook."""
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from boost_search import variants
from candidate import panels
import model as m

def check(root):
    nb=json.loads(Path(__file__).with_name("day99_boost.ipynb").read_text())
    with tempfile.TemporaryDirectory() as d:
        target=Path(d)/"submission.csv"
        ns={"__name__":"__main__","root":root,"target":target}
        for c in nb["cells"]:
            if c["cell_type"]=="code":
                assert not c["outputs"]
                code="".join(c["source"]).replace("submit_boost(locate())","submit_boost(root,target)")
                exec(code,ns)
        sub=pd.read_csv(target,dtype={m.ID:str})
        tr,x,k=m.load_features(root,"train")
        te,z,j=m.load_features(root,"test")
        with threadpool_limits(limits=1):
            risks=variants(panels(tr,x,k),panels(te,z,j),tr.PROGRESSDAY.to_numpy(float),
                           tr.PROGRESS.to_numpy(float),te.STUDYTYPE.to_numpy())["v2_boost"]
        np.testing.assert_allclose(sub.prediction,risks,atol=1e-14)
        assert list(sub[m.ID])==list(te.index)
        print("Exact selected variant agreement. Rows:",len(sub))
if __name__=="__main__":
    import sys
    check(Path(sys.argv[1]))
