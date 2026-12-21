"""No competition records are used by these tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
import model as m


def fake(root, split, n):
    rng = np.random.default_rng(42 if split == "train" else 43)
    names = """AGEGROUP MENOSTAT STAGEINIT STAGEBSL META LOC RECSTATUS1 RECSTATUS2 RECSTATUS3
    HISTGRAD THERAPY1 THERAPY2 THERAPY3 THERAPY4 METALOC1 METALOC2 METALOC3 METALOC4 METALOC5
    METALOC6 STAGEINITDAY SAECOUNT CTCCOUNT CMCOUNT MHCOUNT AEACNRIB""".split()
    df = pd.DataFrame(rng.integers(0, 2, size=(n, len(names))), columns=names)
    df[m.ID] = [f"{i + (0 if split == 'train' else 5000):016x}" for i in range(n)]
    df["STUDYTYPE"] = 2 if split == "train" else (np.arange(n) % 2 + 1)
    if split == "train":
        df["PROGRESSDAY"] = 100 + 300 * (1 - df.METALOC1) + rng.integers(0, 80, n)
        df["PROGRESS"] = rng.integers(0, 2, n)
    else:
        df[[m.ID]].iloc[::-1].assign(prediction=0.).to_csv(root / "sample_submission.csv", index=False)
    df.to_csv(root / f"{split}.csv", index=False)
    (root / split).mkdir()
    schema = {
        "PriorMED": "PTMEDSTARTDAY PTMEDNAM PTMEDSET PTMEDBRESP PTMEDREAS PTMEDENDDAY",
        "PriorRAD": "RADIOSTARTDAY RADIOLOC", "PriorSUR": "SURGERYDAY SURGERYRESIDIS",
        "ECOG": "ECOGDAY ECOG", "VS": "VSTESTDAY HRTRATE WEIGHT HEIGHT DIABP SYSBP",
        "ECG": "ECGDAY QTCFTIME EGHEARTRAT", "QS1": "QSDAY SCORE1 SCORE2 SCORE3",
        "QS2": "QSDAY SCORE4 SCORE5"}
    for table, fields in schema.items():
        fields = fields.split()
        ids = np.repeat(df[m.ID].iloc[1:].to_numpy(), 2)
        data = pd.DataFrame(rng.integers(1, 5, size=(len(ids), len(fields))), columns=fields)
        data[m.ID] = ids
        data[fields[0]] = np.tile([-1, 99], n - 1)
        if split == "test" and table in ("QS2", "PriorMED", "ECG"):
            data = data.iloc[:0]
        data.to_csv(root / split / (table + ".csv"), index=False)


class TestDay99(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(m.concordance([1, 1, 1], [1, 1, 0], [1, 2, 1]), .75)
        self.assertEqual(m.concordance([1, 2, 3], [0, 1, 1], [8, 2, 1]), 1.)
        self.assertEqual(m.score(np.array([1,2,1,2,3]), np.ones(5),
                                 np.array([5,1,8,9,10]), np.array([1,1,2,2,2])), .5)
        with self.assertRaises(ValueError):
            m.concordance([1, 1], [1, 1], [2, 1])

    def test_cox(self):
        t = np.array([4, 1, 3, 1, 4, 1])
        e = np.array([1, 1, 0, 1, 1, 0])
        ph = m.Cox(t, e)
        z = np.linspace(-1, 2, len(t))
        expected = np.mean([np.log(np.exp(z[t >= t[i]]).sum()) - z[i] for i in np.flatnonzero(e)])
        self.assertAlmostEqual(ph.loss_grad(z)[0], expected)
        self.assertLess(check_grad(lambda v: ph.loss_grad(v)[0], lambda v: ph.loss_grad(v)[1], z), 1e-6)

    def test_rank(self):
        raw = np.tile([1., 4, 3, 2], (3,1)).T
        domains = np.array([1,1,2,2])
        np.testing.assert_allclose(m.rank_blend(raw, domains), [.25,.75,.75,.25])

    def test_notebook(self):
        nb = json.loads(Path("day99.ipynb").read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual("".join("".join(c["source"]) for c in code), Path("model.py").read_text())
        for c in code:
            self.assertEqual(c["outputs"], [])
            compile("".join(c["source"]), "notebook", "exec")

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake(root, "train", 220)
            fake(root, "test", 13)
            _, features, _ = m.load_features(root, "train")
            self.assertFalse({"PROGRESS", "PROGRESSDAY", "STUDYTYPE", m.ID} & set(features))
            report = m.run(root, root / "submission.csv")
            self.assertGreater(report.loc["Blend", "mean_C"], .65)
            sub = pd.read_csv(root / "submission.csv", dtype={m.ID:str})
            self.assertEqual(sub[m.ID].tolist(), pd.read_csv(root / "test.csv", dtype={m.ID:str})[m.ID].tolist())
            self.assertEqual(len(sub), 13)
            vs = root / "test/VS.csv"
            df = pd.read_csv(vs, dtype={m.ID:str})
            df.loc[0,"VSTESTDAY"] = 100
            df.to_csv(vs, index=False)
            with self.assertRaisesRegex(ValueError, "dates"):
                m.load_features(root, "test")


if __name__ == "__main__":
    unittest.main()
