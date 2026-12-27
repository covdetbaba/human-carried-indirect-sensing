"""Mean index by frequency band and contact condition, by mode, and by case (Table 6, Fig. 9, Section 3.1)."""

import pandas as pd, numpy as np, json
from scipy import stats

R = {}
d = pd.read_pickle('work/scores.pkl')
d['contact'] = d.contact.astype(str)
prim = {'B': 'sv1', 'T': 'sv1', 'L': 'y', 'A': 'x'}


def ci(v):
    v = np.asarray(v, float)
    return (
        [round(float(v.mean()), 2), round(float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5), 2)]
        if len(v) > 1
        else [round(float(v.mean()), 2), None]
    )


K = d[(d.label != 'none') & (~d.shared)]
K = K[K.curve.astype(str) == K.fam.astype(str).map(prim)].copy()
K['pdb'] = -10 * np.log10(1 - K.Po.clip(0, 0.999999))
K.to_pickle('work/known.pkl')
W = K[(K.set == 'walk') & (K.tau == 0)]
BT = W[W.fam.isin(['B', 'T'])]
nm = {'switch': 'alternating', 'mean': 'average', 'both': 'two-foot', 'left': 'one-foot'}
print(
    'scored modes per rep:',
    BT[(BT.contact == 'switch') & (BT.part == 'hip')].groupby('rep').size().tolist(),
    ' in 2.5-20:',
    BT[(BT.contact == 'switch') & (BT.part == 'hip') & (BT.f >= 2.5) & (BT.f < 20)].groupby('rep').size().tolist(),
)
print('\n1. mean index by band, contact')
for lo, hi in ((0, 2.5), (2.5, 20), (20, 25), (25, 50)):
    x = BT[(BT.f >= lo) & (BT.f < hi) & BT.part.isin(['wrist', 'hip'])]
    for c in ('switch', 'mean', 'both', 'left'):
        y = x[x.contact == c].groupby(['rep', 'part'], observed=True)[['di', 'pdb']].mean().unstack()
        w, h = y['di']['wrist'], y['di']['hip']
        r = dict(wrist=ci(w), hip=ci(h), gap=ci(w - h), pw=ci(y['pdb']['wrist']), ph=ci(y['pdb']['hip']))
        R[f'band{lo}-{hi}|{c}'] = r
        print(f'{lo:4}-{hi:<4} {nm[c]:11s}', r)
    a = x[x.contact == 'switch'].groupby(['rep', 'part'], observed=True).di.mean().unstack()
    b = x[x.contact == 'mean'].groupby(['rep', 'part'], observed=True).di.mean().unstack()
    ga, gb = (a.wrist - a.hip), (b.wrist - b.hip)
    R[f'band{lo}-{hi}|change'] = dict(gap=ci(ga - gb), hip=ci(b.hip - a.hip), wrist=ci(b.wrist - a.wrist))
    print(
        '           change when switching is removed: gap',
        ci(gb - ga),
        'hip',
        ci(b.hip - a.hip),
        'wrist',
        ci(b.wrist - a.wrist),
    )
print('\n2. by mode')
x = W[W.part.isin(['wrist', 'hip'])]
t = x[x.contact.isin(['switch', 'mean'])].groupby(['label', 'contact', 'part'], observed=True).di.mean().unstack([1, 2])
n = (
    x[(x.contact == 'switch') & (x.part == 'hip')]
    .groupby('label', observed=True)
    .agg(
        n=('di', 'size'),
        fmin=('f', 'min'),
        fmed=('f', 'median'),
        fmax=('f', 'max'),
        decks=('sel', 'nunique'),
        cases=('case', 'nunique'),
    )
)
print(pd.concat([t, n], axis=1).round(1).to_string())
print('\n3. by case (mean of 5 realizations), 2.5-20 Hz')
y = (
    BT[(BT.f >= 2.5) & (BT.f < 20) & BT.part.isin(['wrist', 'hip']) & BT.contact.isin(['switch', 'mean'])]
    .groupby(['case', 'rep', 'contact', 'part'], observed=True)
    .di.mean()
    .unstack([2, 3])
)
g = pd.DataFrame(
    dict(
        alt=y['switch']['wrist'] - y['switch']['hip'],
        avg=y['mean']['wrist'] - y['mean']['hip'],
        hl=y['mean']['hip'] - y['switch']['hip'],
    )
).dropna()
c = g.groupby('case', observed=True).mean()
R['cases'] = dict(
    n=len(c),
    gap_pos=int((c.alt > 0).sum()),
    shrinks=int((c.alt.abs() > c.avg.abs()).sum()),
    hip_up=int((c.hl > 0).sum()),
    alt_median=round(c.alt.median(), 1),
    avg_median=round(c.avg.median(), 1),
    runs=len(g),
    runs_hip_up=int((g.hl > 0).sum()),
)
print(R['cases'])
print(c[(c.alt.abs() <= c.avg.abs()) | (c.hl <= 0)].round(1))
print(c.sort_values('alt').round(1).to_string()[:3500])
json.dump(R, open('results/gap.json', 'w'), indent=1)
