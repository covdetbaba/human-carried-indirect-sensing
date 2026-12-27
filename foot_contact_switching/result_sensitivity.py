"""Sensitivity to switching depth, body parameters, arm frequency, leg stiffness, hip coupling, and walking speed (Section 3.4)."""

from common import *
import score_all as tab

R = {}
K['contact'] = K.contact.astype(str)


def gap(x, by):
    y = x.groupby(by + ['part'], observed=True).di.mean().unstack()
    y['gap'] = y.wrist - y.hip
    return y


print('A. dose (mean coupling held, depth of switching varied), baseline deck, 5 realizations')
b = band(K[(K.tau == 0) & (K.part.isin(['wrist', 'hip']))])
base = b[(b.set == 'walk') & (b.name.astype(str).str.endswith('_base')) & (b.noise == 'None')]
S = {0: base[base.contact == 'mean'], 1: base[base.contact == 'switch']}
for q in (0.25, 0.5, 0.75):
    S[q] = b[(b.set == 'doseM') & (b.contact == f"['dose', {q}]")]
R['dose'] = {}
for q in sorted(S):
    y = gap(S[q], ['rep'])
    R['dose'][q] = dict(wrist=ci(y.wrist), hip=ci(y.hip), gap=ci(y.gap))
    print(q, R['dose'][q], len(S[q]))
print('\nB. 40 random body-parameter sets')
x = b[b.set == 'body']
y = gap(x, ['name']).reset_index()
y['c'] = y.name.astype(str).str.split('_').str[0]
y['b'] = y.name.astype(str).str.split('_').str[1]
p = y.pivot(index='b', columns='c', values=['wrist', 'hip', 'gap'])
for c in ('switch', 'mean', 'both'):
    R['body|' + c] = dict(
        gap=ci(p['gap'][c]),
        med=round(p['gap'][c].median(), 1),
        p10=round(p['gap'][c].quantile(0.1), 1),
        p90=round(p['gap'][c].quantile(0.9), 1),
        wrist=ci(p['wrist'][c]),
        hip=ci(p['hip'][c]),
        positive=int((p['gap'][c] > 0).sum()),
    )
    print(c, R['body|' + c])
R['body|counts'] = dict(
    shrinks=int((p['gap']['switch'] > p['gap']['mean']).sum()),
    hip_up=int((p['hip']['mean'] > p['hip']['switch']).sum()),
    n=len(p),
)
print(R['body|counts'])
print(p['gap'].round(1).T.to_string())
print('\nC. arm frequency and stiff walking leg')
for f in (12, 22, 30):
    y = gap(b[(b.set == 'arm') & b.name.astype(str).str.startswith(f'f{f}_')], ['rep'])
    R[f'arm{f}'] = dict(wrist=ci(y.wrist), hip=ci(y.hip), gap=ci(y.gap))
    print('arm', f, R[f'arm{f}'])
for c in ('switch', 'mean', 'both'):
    y = gap(b[(b.set == 'stiffwalk') & (b.contact == c)], ['rep'])
    R['stiff|' + c] = dict(wrist=ci(y.wrist), hip=ci(y.hip), gap=ci(y.gap))
    print('stiff leg', c, R['stiff|' + c])
print('\nD. left-right hip coupling')
for k in (10, 30, 100, 300, 1000):
    for c in ('switch', 'mean'):
        y = gap(b[(b.set == 'pelvis') & b.name.astype(str).str.startswith(f'{c}_k{k}_')], ['rep'])
        R[f'pel{k}|{c}'] = dict(wrist=ci(y.wrist), hip=ci(y.hip), gap=ci(y.gap))
        print(k, c, R[f'pel{k}|{c}'])
print('\nE. step-timing error (realization 0, 52 cases)')
t = K[(K.set == 'walk') & (K.rep == 0) & K.part.isin(['wrist', 'hip']) & K.contact.isin(['switch', 'mean'])]
for lo, hi in ((0, 2.5), (2.5, 20), (20, 50)):
    y = band(t, lo, hi).groupby(['contact', 'tau', 'part'], observed=True).di.mean().unstack([0, 2]).round(1)
    print(lo, hi)
    print(y.to_string())
    R[f'timing{lo}-{hi}'] = {
        f'{c}|{p}|{ta}': float(y[(c, p)][ta]) for c in ('switch', 'mean') for p in ('wrist', 'hip') for ta in y.index
    }
print('\nF. walking speed (5 realizations)')
v = b[(b.set == 'walk') & b.contact.isin(['switch', 'mean']) & (b.noise == 'None')]
for s in range(5):
    sel = '{}' if s == 2 else json.dumps({'walk_speed': s})
    q = v[v.sel == sel]
    for c in ('switch', 'mean'):
        y = gap(q[q.contact == c], ['rep'])
        R[f'speed{s}|{c}'] = dict(wrist=ci(y.wrist), hip=ci(y.hip), gap=ci(y.gap))
        print(s, c, R[f'speed{s}|{c}'])
json.dump(R, open('results/sensitivity.json', 'w'), indent=1)
