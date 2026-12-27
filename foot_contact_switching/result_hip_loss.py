"""Paired index loss at the hip (average contact minus alternating contact) by realization: speed, depth, coupling, arm, stiff leg."""

from common import *

R = {}
K['contact'] = K.contact.astype(str)
b = band(K[(K.tau == 0) & (K.part.isin(['wrist', 'hip']))]).copy()
b['nm'] = b.name.astype(str)
g = lambda x: x.groupby(['rep', 'part'], observed=True).di.mean().unstack()
base = b[(b.set == 'walk') & b.nm.str.endswith('_base') & (b.noise == 'None')]
M = g(base[base.contact == 'mean'])


def out(k, A, Bm):
    d = dict(
        hip=ci(Bm.hip - A.hip),
        wrist=ci(Bm.wrist - A.wrist),
        gapA=ci(A.wrist - A.hip),
        gapM=ci(Bm.wrist - Bm.hip),
        shrink=ci((A.wrist - A.hip) - (Bm.wrist - Bm.hip)),
    )
    R[k] = d
    print(k, d)


out('depth1', g(base[base.contact == 'switch']), M)
for q in (0.25, 0.5, 0.75):
    out(f'depth{q}', g(b[(b.set == 'doseM') & (b.contact == f"['dose', {q}]")]), M)
for k in (10, 30, 100, 300, 1000):
    out(
        f'pel{k}',
        g(b[(b.set == 'pelvis') & b.nm.str.startswith(f'switch_k{k}_')]),
        g(b[(b.set == 'pelvis') & b.nm.str.startswith(f'mean_k{k}_')]),
    )
out(
    'stiff',
    g(b[(b.set == 'stiffwalk') & (b.contact == 'switch')]),
    g(b[(b.set == 'stiffwalk') & (b.contact == 'mean')]),
)
v = b[(b.set == 'walk') & (b.noise == 'None')]
for s in range(5):
    sel = '{}' if s == 2 else json.dumps({'walk_speed': s})
    q = v[v.sel == sel]
    out(f'speed{s}', g(q[q.contact == 'switch']), g(q[q.contact == 'mean']))
x = b[b.set == 'body'].copy()
x['b'] = x.nm.str.split('_').str[1]
h = x.groupby(['b', 'contact', 'part'], observed=True).di.mean().unstack([1, 2])
d = (h['switch']['wrist'] - h['switch']['hip']) - (h['mean']['wrist'] - h['mean']['hip'])
R['body'] = dict(
    shrink=ci(d),
    min=round(d.min(), 1),
    max=round(d.max(), 1),
    hip=ci(h['mean']['hip'] - h['switch']['hip']),
    wrist=ci(h['mean']['wrist'] - h['switch']['wrist']),
)
print('body', R['body'])
# noise-floor factor above 25 Hz and in 2.5-20 Hz
w = K[(K.set == 'walk') & (K.tau == 0) & K.part.isin(['wrist', 'hip']) & K.contact.isin(['switch', 'mean'])]
for lo, hi in ((2.5, 20), (25, 50)):
    y = band(w, lo, hi)
    t = y.groupby(['contact', 'part', 'rep'], observed=True)[['Pb', 'Po', 'F']].mean()
    for c in ('switch', 'mean'):
        for p in ('wrist', 'hip'):
            R[f'factors|{lo}-{hi}|{c}|{p}'] = {k: ci(t.loc[c].loc[p][k]) for k in ('Pb', 'Po', 'F')}
            print(lo, hi, c, p, R[f'factors|{lo}-{hi}|{c}|{p}'])
json.dump(R, open('results/hip_loss.json', 'w'), indent=1)
