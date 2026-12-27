"""Half-power bandwidth of every scored mode divided by the stride frequency of its case."""

import pandas as pd, numpy as np, json, pickle, score_all as tab
from scipy import stats

d = pd.read_pickle('work/scores.pkl')
d = d.astype({c: str for c in ('set', 'contact', 'sel', 'part', 'curve', 'label', 'fam', 'case')})
w = d[
    (d.set == 'walk')
    & (d.contact != 'left')
    & (d.tau == 0)
    & d.part.isin(['wrist', 'hip'])
    & (d.label != 'none')
    & (~d.shared)
    & d.fam.isin(['B', 'T'])
    & (d.curve == 'sv1')
].copy()
fp = {0: 1.55, 1: 1.775, 2: 2.0, 3: 2.225, 4: 2.45}


def meta(s):
    s = json.loads(s)
    fe, aM, bK = tab.fe_all(s)
    return aM, bK, fp[s.get('walk_speed', 2)] / 2


M = {s: meta(s) for s in w.sel.unique()}
w['bw'] = [2 * f * (M[s][0] / (4 * np.pi * f) + M[s][1] * np.pi * f) for s, f in zip(w.sel, w.f)]
w['r'] = w.bw / [M[s][2] for s in w.sel]
w['pdb'] = -10 * np.log10(1 - w.Po.clip(0, 0.99999))
p = w.pivot_table(index=['rep', 'case', 'label', 'f', 'r'], columns=['contact', 'part'], values=['di', 'pdb']).dropna()
p.columns = ['|'.join(c) for c in p.columns]
p = p.reset_index()
b = [0, 0.05, 0.1, 0.2, 0.4, 0.7, 1, 1.5, 2.5, 4, 8, 30]
p['bin'] = pd.cut(p.r, b)
q = p.groupby('bin', observed=True)
t = pd.DataFrame(
    {
        'n': q.size(),
        'decks x modes': q.apply(lambda x: len(x[['case', 'label']].drop_duplicates()), include_groups=False),
    }
)
for v in ('di', 'pdb'):
    for part in ('hip', 'wrist'):
        t[f'{v} {part} const'] = q[f'{v}|mean|{part}'].mean()
        t[f'{v} {part} switch'] = q[f'{v}|switch|{part}'].mean()
t['hip loss'] = t['di hip const'] - t['di hip switch']
t['wrist loss'] = t['di wrist const'] - t['di wrist switch']
print(t.round(1).to_string())
print(p[(p.r > 0.2) & (p.r <= 1.5)].groupby('label').size())
p.to_pickle('work/bw.pkl')
