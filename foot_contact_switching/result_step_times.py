"""Index with exact, wrong, and estimated step times (Fig. 12(d), Section 3.4.4)."""

from common import *
import scoring as sc, glob

rows = []
st = []
for f in sorted(glob.glob('out2/tref__*.npz')):
    z = np.load(f)
    m = json.loads(str(z['meta']))
    s = json.loads(str(z['stat']))
    R_, b, T, row = sc.refs('walking', m['sel'])
    h = max(1 / T, sc.DG)
    grp = sc.H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(R_, b)])
    sh = {R_[i][0] for g in grp if len(g) > 1 for i in g}
    st += [(x[0][:-1], x[1], x[2]) for x in s]
    e = np.load(f.replace('out2/tref__', 'out/walk__').replace('mean_r0', 'mean_r0'))
    for q in ('exact', 'raw20', 'ref20', 'ref20amp5'):
        for p in ('wrist', 'hip'):
            if q == 'exact':
                S, B = e[f'{p}|flex|sv1|None|0.0'], e[f'{p}|rigid|sv1|None|0.0']
            else:
                S, B = z[f'{q}|{p}|flex|sv1'], z[f'{q}|{p}|rigid|sv1']
            S, B = sc.smooth(sc.quant(S)), sc.smooth(sc.quant(B))
            for (l, fr), (a, c) in zip(R_, b):
                if l[0] in 'BT' and l not in sh:
                    rows.append((m['contact'], m['name'], q, p, l, fr, sc.mode(S, B, fr, a, c, h)['oi']))
d = pd.DataFrame(rows, columns=['contact', 'name', 'q', 'part', 'label', 'f', 'di'])
R = {}
for lo, hi in ((0, 2.5), (2.5, 20), (20, 50)):
    t = d[(d.f >= lo) & (d.f < hi)].groupby(['q', 'contact', 'part']).di.mean()
    n = len(d[(d.f >= lo) & (d.f < hi) & (d.q == 'exact') & (d.contact == 'switch') & (d.part == 'hip')])
    print(lo, hi, n)
    print(t.unstack([1, 2]).round(1).to_string())
    for k, v in t.items():
        R[('' if lo == 2.5 else f'{lo}-{hi}|') + '|'.join(k)] = round(float(v), 1)
s = pd.DataFrame(st, columns=['part', 'after', 'before'])
print(s.groupby('part')[['before', 'after']].describe().T.round(2).to_string())
json.dump(R, open('results/step_times.json', 'w'), indent=1)
