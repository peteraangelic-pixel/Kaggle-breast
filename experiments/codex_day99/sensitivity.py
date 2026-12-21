"""Private second pass on new partitions of the SAME registry patients."""
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
import pandas as pd
from multiprocessing import get_context
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import benchmark as b
from finalists import predict_final
import model as m


@threadpool_limits.wrap(limits=1)
def evaluate(task):
    seed, k, tr, va = task
    t, e = b.times[tr], b.events[tr]
    training, validation = {}, {}
    for key, df in b.views.items():
        training[key] = df.iloc[tr]
        normal = df.iloc[va]
        no_qs = normal.copy()
        for col in df.columns:
            if col.startswith("SCORE") or col == "health":
                no_qs[col] = np.nan
        no_visits = no_qs.copy()
        for col in df.columns:
            if col.startswith(("ECOG","weight","wloss","ecog","pulse")):
                no_visits[col] = np.nan
        validation[key] = pd.concat([normal,no_qs,no_visits])
    groups = np.repeat([0,1,2], len(va))
    finalists = predict_final(training,validation,t,e,groups)
    baseline = m.fit_predict(training["full"],validation["full"],training["core"].shape[1],t,e,groups)[:,-1]
    result = []
    for label, block in zip(["normal","no_QS","limited"], np.split(np.column_stack([baseline,finalists]),3)):
        scores = b.measure(b.times[va], b.events[va], dict(zip(["v1","mix1","pair","combined"],block.T)))
        result.append(dict(scenario=label,seed=seed,fold=k,**scores))
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        lib = str(Path(d) / "metric.so")
        subprocess.run(["cc","-O3","-shared","-fPIC",str(b.HERE/"metric.c"),"-o",lib],check=True)
        b.init(root,lib)
        tasks = []
        for seed in range(421,426):
            folds = StratifiedKFold(5,shuffle=True,random_state=seed)
            tasks.extend((seed,k,tr,va) for k,(tr,va) in enumerate(folds.split(b.times,b.events)))
        with get_context("spawn").Pool(7,initializer=b.init,initargs=(root,lib)) as pool:
            result = pd.DataFrame([row for rows in pool.map(evaluate,tasks) for row in rows])
    result = result.set_index(["scenario","seed","fold"])
    print(result.groupby(level=0).mean().round(6))
    print("Wins against baseline")
    print(result.gt(result.v1,axis=0).groupby(level=0).sum())
    print(result.loc["normal"].groupby(level=0).mean().round(6))
