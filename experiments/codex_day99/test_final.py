"""Offline smoke tests of the exact final notebook."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from test_model import fake
from finalists import predict_final
from candidate import panels
import model as m

def execute(root):
    nb = json.loads((Path(__file__).parent / "day99_rank.ipynb").read_text())
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "submission.csv"
        ns = {"__name__":"__main__", "root":root, "target":target}
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                assert not c["outputs"]
                code = "".join(c["source"]).replace("submit_final(locate())", "submit_final(root, target)")
                exec(code, ns)
        sub = pd.read_csv(target, dtype={m.ID:str})
        tr,x,k = m.load_features(root, "train")
        te,z,j = m.load_features(root, "test")
        with m.threadpool_limits(limits=1):
            risks = predict_final(panels(tr,x,k),panels(te,z,j),tr.PROGRESSDAY.to_numpy(float),
                                  tr.PROGRESS.to_numpy(float),te.STUDYTYPE.to_numpy())[:,2]
        np.testing.assert_allclose(sub.prediction,risks)
        assert list(sub[m.ID]) == list(te.index)
        return len(sub)


class TestFinal(unittest.TestCase):
    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake(root,"train",220)
            fake(root,"test",13)
            self.assertEqual(execute(root), 13)
