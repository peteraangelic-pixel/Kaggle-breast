"""Cross-check the compiled metric on ties and right-censored examples."""
import tempfile
from pathlib import Path
import subprocess
import unittest
import numpy as np
import benchmark as b
from test_model import fake
import model as m


class TestNative(unittest.TestCase):
    def test_many(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake(root, "train", 100)
            lib = str(root / "test.so")
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(b.HERE/"metric.c"), "-o", lib], check=True)
            b.init(root, lib)
            rng = np.random.default_rng(433)
            for _ in range(50):
                t = rng.integers(1, 21, size=120).astype(float)
                e = rng.integers(0, 2, size=120).astype(float)
                risks = {i:rng.integers(0, 5, size=120) for i in range(5)}
                out = b.measure(t, e, risks)
                for k, pred in risks.items():
                    self.assertAlmostEqual(m.concordance(t,e,pred), out[k])


if __name__ == "__main__":
    unittest.main()
