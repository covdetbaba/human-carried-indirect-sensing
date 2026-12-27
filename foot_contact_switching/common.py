"""Confidence intervals and frequency-band filter used by the result scripts."""

import pandas as pd, numpy as np, json
from scipy import stats


def ci(v, k=2):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (
        [round(float(v.mean()), k), round(float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5), k)]
        if len(v) > 1
        else [round(float(v.mean()), k), None]
    )


K = pd.read_pickle('work/known.pkl')


def band(x, lo=2.5, hi=20):
    return x[(x.f >= lo) & (x.f < hi) & x.fam.isin(['B', 'T'])]
