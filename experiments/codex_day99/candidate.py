"""Additional clinical features for Day 99."""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor


def panels(base, x, ncore):
    y = x.copy()
    y["recurrence"] = (1 - y.stage_IV_initial) * y.log_dx
    y["recent_recurrence"] = (1 - y.stage_IV_initial) * (y.log_dx < np.log1p(730))
    y["mets2"] = (y.sites >= 2).astype(float)
    y["mets3"] = (y.sites >= 3).astype(float)
    y["wloss"] = (-y.weight_pct).clip(lower=0)
    y["wloss5"] = (y.weight_pct < -5).astype(float)
    y["ecog2"] = (y.ECOG_last >= 2).astype(float)
    y["pretreated"] = (y.med_count > 0).astype(float)
    y["health"] = pd.concat([y.SCORE1_last, y.SCORE2_last, 100-y.SCORE3_last], axis=1).mean(axis=1)
    y["pulse"] = y[["HRTRATE_last", "EGHEARTRAT_last"]].mean(axis=1)
    y["any_sae"] = (y.SAECOUNT > 0).astype(float)
    y["ctc_yn"] = (y.CTCCOUNT > 0).astype(float)
    y["any_change"] = y.action_1 + y.action_2
    important = ("HISTGRAD RECSTATUS2 METALOC1 METALOC2 METALOC4 METALOC5 METALOC6 sites "
                 "THERAPY1 stage_IV_initial log_dx med_count prior_pd ECOG_last weight_pct").split()
    compact = important + ("AGEGROUP THERAPY2 RECSTATUS1 RECSTATUS3 prior_other rad_count surgery "
                           "recent_med prior_class_5 prior_class_4 ECOG_first health pulse SAECOUNT "
                           "CTCCOUNT any_change").split()
    clinical = compact + ("STAGEINIT short_history prior_class_1 prior_class_2 prior_class_3 "
                          "med_classes residual recent_rad SCORE2_last SCORE3_last SCORE4_last "
                          "SCORE5_last ECOG_delta recurrence recent_recurrence mets2 mets3 "
                          "wloss wloss5 ecog2 pretreated any_sae ctc_yn").split()
    patches = base.filter(regex=r"^(SAESOC_|CTCSOC_|MHSOC_|CMATC_)").fillna(0).clip(0, 1)
    return dict(core=x.iloc[:, :ncore], full=x, small=y[important], compact=y[compact],
                clinical=y[clinical], safety=pd.concat([y[compact], patches], axis=1))


def rankfit(x, z, t, e, penalty):
    # Penalized pairwise logistic loss. Condense pair derivatives to one weight per patient.
    pairs = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    i, j = np.nonzero(pairs)
    def objective(beta):
        v = x @ beta
        delta = v[j] - v[i]
        p = expit(delta) / len(i)
        g = np.bincount(j, p, len(v)) - np.bincount(i, p, len(v))
        return np.logaddexp(0., delta).mean() + penalty * (beta @ beta) / 2, x.T @ g + penalty * beta
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return z @ result.x


def extra_risk(x, z, t, e, leaf):
    # Nelson-Aalen martingale residual at the null model.
    tm, idx, count = np.unique(t, return_inverse=True, return_counts=True)
    haz = np.bincount(idx, e) / np.cumsum(count[::-1])[::-1]
    label = e - np.cumsum(haz)[idx]
    reg = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=leaf,
                              max_features=.65, n_jobs=1, random_state=299)
    return reg.fit(x, label).predict(z)
