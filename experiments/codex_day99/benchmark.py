"""Local competition-only validation. No training records or predictions are written."""
import ctypes as ct
from multiprocessing import get_context
from pathlib import Path
import tempfile
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import model as m
from candidate import panels, rankfit, extra_risk

HERE = Path(__file__).parent.resolve()
F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")


def init(root, lib):
    global views, times, events, metric
    base, x, ncore = m.load_features(root, "train")
    assert set(base.STUDYTYPE) == {2}
    views = panels(base, x, ncore)
    times, events = base.PROGRESSDAY.to_numpy(float), base.PROGRESS.to_numpy(float)
    metric = ct.CDLL(lib).cindex_many
    metric.argtypes = [ct.c_int, ct.c_int, F64, F64, F64, F64]
    metric.restype = None


def measure(t, e, risks):
    mat = np.ascontiguousarray(list(risks.values()), dtype=np.float64)
    assert mat.shape == (len(risks), len(e)) and np.isfinite(mat).all()
    result = np.empty(len(mat))
    metric(len(t), len(mat), np.ascontiguousarray(t), np.ascontiguousarray(e), mat, result)
    assert np.isfinite(result).all()
    return dict(zip(risks, result))


@threadpool_limits.wrap(limits=1)
def fold(task):
    seed, k, tr, va = task
    t, e = times[tr], events[tr]
    ph = m.Cox(t, e)
    risks = {}
    for key, x in views.items():
        a, b = m.transform(x.iloc[tr], x.iloc[va])
        for p in (.03, .1, .2, .4, .8, 1.6, 4.):
            risks[f"{key}_ridge_{p}"] = ph.ridge(a,b,p)
        if key in ("small", "compact", "clinical", "core", "full"):
            for steps in (60, 125, 250):
                risks[f"{key}_boost_{steps}"] = ph.trees(a,b,steps)
            for leaf in (16, 48):
                risks[f"{key}_extra_{leaf}"] = extra_risk(a,b,t,e,leaf)
        if key in ("compact", "clinical", "small"):
            for p in (.04, .2):
                risks[f"{key}_pair_{p}"] = rankfit(a,b,t,e,p)

    def mix(keys, weights):
        return rankdata(np.column_stack([risks[s] for s in keys.split()]), axis=0) @ np.array(weights)
    risks["baseline"] = mix("core_ridge_0.2 full_ridge_0.4 full_boost_125", [.45,.3,.25])
    risks["mix1"] = mix("small_ridge_0.2 compact_ridge_0.4 clinical_boost_125 compact_extra_48", [.25,.35,.2,.2])
    risks["mix2"] = mix("compact_ridge_0.2 clinical_ridge_0.4 compact_pair_0.2 compact_boost_125", [.30,.3,.2,.2])
    risks["mix3"] = mix("small_ridge_0.2 small_pair_0.04 small_boost_125 small_extra_16", [.4,.25,.2,.15])
    scores = measure(times[va], events[va], risks)
    if k == 0:
        for name in ("baseline", "mix1", "mix2", "mix3"):
            assert abs(scores[name] - m.concordance(times[va],events[va],risks[name])) < 1e-12
    return dict(seed=seed, fold=k, **scores)


def run(root, repeats=5, workers=7):
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        lib = str(Path(d) / "metric.so")
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(HERE/"metric.c"), "-o", lib], check=True)
        init(root, lib)
        tasks = []
        for seed in range(m.SEED, m.SEED + repeats):
            split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            tasks.extend((seed,k,tr,va) for k,(tr,va) in enumerate(split.split(times, events)))
        with get_context("spawn").Pool(workers, initializer=init, initargs=(root,lib)) as pool:
            result = pd.DataFrame(pool.map(fold, tasks)).set_index(["seed","fold"])
    change = result.subtract(result.baseline, axis=0)
    summary = pd.DataFrame({"mean":result.mean(), "sd":result.std(), "vs_base":change.mean(),
                            "wins":(change > 0).sum()}).sort_values("mean", ascending=False)
    print(f"{len(result)} folds, {len(summary)} scores per fold, {time.perf_counter()-start:.1f} s")
    print(summary.round(6).to_string())
    print("Paired changes per repeat, first five models:")
    print(change[summary.index[:5]].groupby(level=0).mean().round(6).to_string())
    return result


if __name__ == "__main__":
    run(Path(sys.argv[1]))
