"""Re-evaluate preselected candidates under different validation conditions."""
from pathlib import Path
import pandas as pd
from model import Cox, transform, load_features, ID
from candidate import panels, extra_risk, rankfit
CHOICE = 2
import numpy as np
from scipy.stats import rankdata


def predict_final(train, valid, times, events, domains):
    ph = Cox(times, events)
    x0,z0 = transform(train["small"], valid["small"])
    x1,z1 = transform(train["compact"], valid["compact"])
    x2,z2 = transform(train["clinical"], valid["clinical"])
    predictions = np.column_stack([
        ph.ridge(x0,z0,.2), ph.ridge(x1,z1,.4),
        ph.trees(x2,z2,125), extra_risk(x1,z1,times,events,48),
        rankfit(x1,z1,times,events,.2)])
    ranked = np.zeros_like(predictions)
    for d in np.unique(domains):
        ix = domains == d
        ranked[ix] = (rankdata(predictions[ix], axis=0) - .5) / ix.sum()
    blend = ranked[:, :4] @ np.array([.25,.35,.2,.2])
    pair = ranked[:, 4]
    return np.column_stack([blend, pair, .5*(blend+pair)])


def submit_final(root, output=Path("submission.csv")):
    train, x, k = load_features(root, "train")
    test, z, j = load_features(root, "test")
    if k != j or not x.columns.equals(z.columns):
        raise ValueError("Check train/test schemas")
    t, e = train.PROGRESSDAY.to_numpy(float), train.PROGRESS.to_numpy(float)
    if not (np.isfinite(t).all() and (t > 99).all() and np.isin(e, [0,1]).all()):
        raise ValueError("Invalid training labels")
    preds = predict_final(panels(train,x,k), panels(test,z,j), t, e, test.STUDYTYPE.to_numpy())
    sub = pd.DataFrame({ID:test.index, "prediction":preds[:, CHOICE]})
    sample = pd.read_csv(root / "sample_submission.csv", dtype={ID:"string"})
    if (list(sample.columns) != list(sub.columns) or not np.isfinite(preds).all()
        or len(sample) != len(test) or set(sample[ID]) != set(test.index)):
        raise ValueError("Check template or risk scores")
    sub.to_csv(output, index=False, encoding="utf-8")
    print("Patients:", len(train), "Saved", output, "rows:", len(sub))
