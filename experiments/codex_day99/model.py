"""Day 99. Standalone offline research pipeline for the Novartis Kaggle competition."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

ID = "USUBJID"
SEED = 299
NAMES = ["Cox core", "Cox extended", "Cox trees", "Blend"]


def read(path):
    frame = pd.read_csv(path, dtype={ID: "string"}, low_memory=False)
    if frame[ID].isna().any():
        raise ValueError(f"Missing identifier in {path.name}")
    return frame.set_index(ID).apply(pd.to_numeric, errors="coerce")


def load_features(root, split):
    """Fixed allowlist. Derived quantities are computed within one patient only."""
    base = read(root / f"{split}.csv")
    if not base.index.is_unique or base.empty or not base.STUDYTYPE.isin([1, 2]).all():
        raise ValueError("Invalid patient IDs or study types")
    def table(name, day):
        rows = read(root / split / (name + ".csv"))
        if not rows.index.isin(base.index).all() or (rows[day] > 99).any():
            raise ValueError(f"Check IDs or dates in {name}")
        return rows.sort_values(day, kind="stable", na_position="first")

    sites = [f"METALOC{i}" for i in range(1, 7)]
    core = base[["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
                 "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD",
                 "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"] + sites].copy()
    core["HISTGRAD"] = core.HISTGRAD.replace(99, np.nan)
    core["sites"] = core[sites].sum(axis=1, min_count=1)
    core["stage_change"] = core.STAGEBSL - core.STAGEINIT
    dx_days = (-base.STAGEINITDAY).clip(lower=0)
    core["log_dx"] = np.log1p(dx_days)
    core["stage_IV_initial"] = core.STAGEINIT.eq(8).where(core.STAGEINIT.notna()).astype(float)
    extra = pd.DataFrame(index=base.index)
    extra["short_history"] = np.exp(-dx_days / 365.25)
    for count in ["SAECOUNT", "CTCCOUNT", "CMCOUNT", "MHCOUNT"]:
        extra[count] = np.log1p(base[count].clip(lower=0))
    for action in (1, 2):
        extra[f"action_{action}"] = base.AEACNRIB.eq(action).astype(float)

    med = table("PriorMED", "PTMEDSTARTDAY")
    rad = table("PriorRAD", "RADIOSTARTDAY")
    surgery = table("PriorSUR", "SURGERYDAY")
    def count_rows(frame):
        return frame.groupby(level=0).size().reindex(base.index, fill_value=0)
    core["med_count"] = np.log1p(count_rows(med))
    core["med_classes"] = med.groupby(level=0).PTMEDNAM.nunique().reindex(base.index, fill_value=0)
    core["prior_pd"] = count_rows(med[(med.PTMEDREAS == 1) | (med.PTMEDBRESP == 4)]).clip(upper=3)
    core["prior_other"] = count_rows(med[med.PTMEDSET == 3]).clip(upper=4)
    core["rad_count"] = np.log1p(count_rows(rad))
    core["surgery"] = count_rows(surgery).clip(upper=1)
    for k in range(1, 7):
        extra[f"prior_class_{k}"] = count_rows(med[med.PTMEDNAM == k]).clip(upper=1)
    extra["rad_brain"] = count_rows(rad[rad.RADIOLOC == 3]).clip(upper=1)
    extra["residual"] = count_rows(surgery[surgery.SURGERYRESIDIS == 1]).clip(upper=1)
    extra["recent_med"] = np.exp((med.PTMEDENDDAY.groupby(level=0).max().clip(upper=99) - 99) / 180)
    extra["recent_rad"] = np.exp((rad.RADIOSTARTDAY.groupby(level=0).max() - 99) / 180)

    longitudinal = [
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("VS", "VSTESTDAY", ["HRTRATE", "WEIGHT", "HEIGHT", "DIABP", "SYSBP"]),
        ("ECG", "ECGDAY", ["QTCFTIME", "EGHEARTRAT"]),
        ("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", "QSDAY", ["SCORE4", "SCORE5"]),
    ]
    for name, day, cols in longitudinal:
        rows = table(name, day).dropna(subset=[day])
        # Average multiple readings from a single day before taking differences.
        daily = rows.reset_index().groupby([ID, day], sort=True)[cols].mean()
        group = daily.groupby(level=0)
        first, last = group.first(), group.last()
        change = (last - first).where(group.count() >= 2)
        for col in cols:
            dest = core if col in {"ECOG", "SCORE1", "SCORE2", "SCORE3", "WEIGHT"} else extra
            dest[col + "_last"] = last[col]
            if col != "HEIGHT":
                extra[col + "_first"] = first[col]
                extra[col + "_delta"] = change[col]
        if name == "VS":
            core["weight_pct"] = 100 * change.WEIGHT / first.WEIGHT.where(first.WEIGHT > 0)
            extra["bmi"] = last.WEIGHT / (first.HEIGHT.where(first.HEIGHT > 0) / 100) ** 2
    both = pd.concat([core, extra], axis=1).astype(float).replace([np.inf, -np.inf], np.nan)
    return base, both, core.shape[1]


def transform(a, b):
    """Estimate clipping limits, imputations and scales only from this training fold."""
    a = a.loc[:, a.notna().sum() >= 10]
    b = b[a.columns]
    low, high = a.quantile(.01), a.quantile(.99)
    med = a.median()
    a = a.clip(low, high, axis=1).fillna(med)
    b = b.clip(low, high, axis=1).fillna(med)
    mu, sd = a.mean(), a.std().clip(lower=.2)
    return ((a - mu) / sd).to_numpy(), ((b - mu) / sd).to_numpy()


def concordance(time, event, risk):
    """Harrell C with higher risk indicating earlier progression."""
    t, e, r = np.asarray(time), np.asarray(event, bool), np.asarray(risk)
    if not np.isfinite(r).all():
        raise ValueError("Non-finite predictions")
    earlier = t[:, None] < t[None, :]
    tied_censored = (t[:, None] == t[None, :]) & ~e[None, :]
    i, j = np.nonzero(e[:, None] & (earlier | tied_censored))
    if not len(i):
        raise ValueError("No comparable pairs")
    return np.mean((r[i] > r[j]) + .5 * (r[i] == r[j]))


def score(t, e, pred, domains):
    """Macro average over observed domains. Only registry C is estimable on train."""
    return np.mean([concordance(t[domains == d], e[domains == d], pred[domains == d])
                    for d in np.unique(domains)])


class Cox:
    """Breslow partial likelihood, one risk set per distinct event time."""
    def __init__(self, t, e):
        self.order = np.argsort(t, kind="stable")
        self.start, self.groups = np.unique(t[self.order], return_index=True, return_inverse=True)[1:]
        self.e = e[self.order].astype(float)
        self.count = np.add.reduceat(self.e, self.start)
        self.n = self.e.sum()
        if self.n == 0:
            raise ValueError("No events")

    def loss_grad(self, eta):
        v = eta[self.order]
        v = v - v.max()
        w = np.exp(v)
        denom = np.cumsum(w[::-1])[::-1][self.start]
        denom = np.maximum(denom, 1e-250)
        expected = w * np.cumsum(self.count / denom)[self.groups]
        grad = np.empty_like(v)
        grad[self.order] = expected - self.e
        loss = self.count @ np.log(denom) - self.e @ v
        return loss / self.n, grad / self.n

    def ridge(self, x, z, penalty):
        def objective(beta):
            value, g = self.loss_grad(x @ beta)
            return value + .5 * penalty * (beta @ beta), x.T @ g + penalty * beta
        result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
        if not result.success:
            raise RuntimeError(result.message)
        return z @ result.x

    def trees(self, x, z, steps=125):
        # Shallow gradient boosting on the negative Cox gradient (martingale residual).
        eta, risk = np.zeros(len(x)), np.zeros(len(z))
        for step in range(steps):
            residual = -self.loss_grad(eta)[1] * self.n
            tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=max(12, len(x)//18),
                                         max_features=.65, random_state=SEED + step)
            tree.fit(x, residual)
            eta += .08 * tree.predict(x)
            risk += .08 * tree.predict(z)
        return risk


def rank_blend(raw, domains):
    ranked = np.zeros_like(raw, dtype=float)
    for d in np.unique(domains):
        ix = domains == d
        ranked[ix] = (rankdata(raw[ix], axis=0) - .5) / ix.sum()
    return ranked @ np.array([.45, .30, .25])


def fit_predict(a, b, core_size, times, events, domains):
    ph = Cox(times, events)
    x0, z0 = transform(a.iloc[:, :core_size], b.iloc[:, :core_size])
    x, z = transform(a, b)
    raw = np.column_stack([ph.ridge(x0, z0, .20), ph.ridge(x, z, .40), ph.trees(x, z)])
    return np.column_stack([raw, rank_blend(raw, domains)])


def locate():
    candidates = [Path("/kaggle/input/competitions/novartis-breastcancer"),
                  Path("/kaggle/input/novartis-breastcancer"), Path("data")]
    for p in candidates:
        if (p / "train.csv").is_file() and (p / "test.csv").is_file():
            return p
    raise FileNotFoundError("Attach novartis-breastcancer to the notebook or use ./data")


@threadpool_limits.wrap(limits=1)
def run(root, output=Path("submission.csv")):
    train, x, ncore = load_features(root, "train")
    test, z, ntest = load_features(root, "test")
    if not x.columns.equals(z.columns) or ntest != ncore:
        raise ValueError("Feature mismatch")
    t, e = train.PROGRESSDAY.to_numpy(float), train.PROGRESS.to_numpy(float)
    if not (np.isfinite(t).all() and (t > 99).all() and np.isin(e, [0, 1]).all()):
        raise ValueError("Invalid outcomes")
    domains, test_domains = train.STUDYTYPE.to_numpy(), test.STUDYTYPE.to_numpy()
    print("Patients, features, core:", len(x), x.shape[1], ncore)
    print("Validation domains:", np.unique(domains), "Models:", NAMES)
    scores, stress = [], []
    for seed in (SEED, SEED + 1):
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        for tr, va in folds.split(x, e):
            valid = x.iloc[va]
            # Stress test: remove all questionnaires in the validation set only.
            masked = valid.copy()
            masked.loc[:, masked.columns.str.startswith("SCORE")] = np.nan
            joined = pd.concat([valid, masked])
            # Rank the two scenarios separately, never combine their patient sets.
            groups = np.r_[domains[va], domains[va] + 10]
            pred = fit_predict(x.iloc[tr], joined, ncore, t[tr], e[tr], groups)
            for log, block in zip((scores, stress), np.split(pred, 2)):
                log.append([score(t[va], e[va], p, domains[va]) for p in block.T])
    report = pd.DataFrame({"mean_C": np.mean(scores, axis=0),
                           "fold_sd": np.std(scores, axis=0, ddof=1),
                           "no_QS_C": np.mean(stress, axis=0)}, index=NAMES)
    print(report.round(5).to_string())
    pred = fit_predict(x, z, ncore, t, e, test_domains)[:, -1]
    sub = pd.DataFrame({ID: test.index, "prediction": pred})
    sample = pd.read_csv(root / "sample_submission.csv", dtype={ID: "string"})
    if (list(sample.columns) != list(sub.columns) or not np.isfinite(pred).all()
            or len(sample) != len(test) or set(sample[ID]) != set(test.index)):
        raise ValueError("Submission does not match template")
    sub.to_csv(output, index=False, encoding="utf-8")
    print("Saved", output, "rows:", len(sub))
    return report


if __name__ == "__main__":
    run(locate())
