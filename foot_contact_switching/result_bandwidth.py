"""Index lost to switching against modal bandwidth over stride frequency, and effect of the smoothing width (Fig. 11(a), Sections 3.3 and 3.4.5)."""

from common import *
import scoring as sc, glob

R = {}
p = pd.read_pickle('work/bw.pkl')
p['hl'] = p['di|mean|hip'] - p['di|switch|hip']
p['wl'] = p['di|mean|wrist'] - p['di|switch|wrist']
p['hd'] = p['pdb|mean|hip'] - p['pdb|switch|hip']
p['wd'] = p['pdb|mean|wrist'] - p['pdb|switch|wrist']
b = [0, 0.1, 0.2, 0.4, 0.7, 1, 1.5, 2.5, 4, 30]
p['bin'] = pd.cut(p.r, b)
T = []
for iv, x in p.groupby('bin', observed=True):
    g = x.groupby('rep')[
        ['hl', 'wl', 'hd', 'wd', 'di|switch|hip', 'di|mean|hip', 'di|switch|wrist', 'di|mean|wrist']
    ].mean()
    T.append(
        dict(
            lo=iv.left,
            hi=iv.right,
            n=len(x),
            modes=len(x[['case', 'label']].drop_duplicates()),
            r=float(x.r.median()),
            hl=ci(g.hl),
            wl=ci(g.wl),
            hd=ci(g.hd),
            wd=ci(g.wd),
        )
    )
    print(T[-1])
R['bins'] = T
for lo, hi in ((0, 0.2), (0.2, 2.5), (2.5, 30)):
    x = p[(p.r > lo) & (p.r <= hi)]
    g = x.groupby('rep')[['hl', 'wl']].mean()
    R[f'r{lo}-{hi}'] = dict(hl=ci(g.hl), wl=ci(g.wl), n=len(x), fmin=round(x.f.min(), 1), fmax=round(x.f.max(), 1))
    print(lo, hi, R[f'r{lo}-{hi}'])
hi = p[(p.f >= 20) & (p.r > 0.2) & (p.r <= 2.5)]
g = hi.groupby('rep')[['hl', 'wl']].mean()
R['above20_narrow'] = dict(hl=ci(g.hl), wl=ci(g.wl), n=len(hi))
lo = p[(p.f >= 20) & (p.r > 2.5)]
g = lo.groupby('rep')[['hl', 'wl']].mean()
R['above20_wide'] = dict(hl=ci(g.hl), wl=ci(g.wl), n=len(lo))
print('above 20 Hz: ratio .2-2.5', R['above20_narrow'], '| wider', R['above20_wide'])
print('\nsmoothing width and storage step')
rows = []
for f in sorted(glob.glob('out/walk__switch_r*.npz')) + sorted(glob.glob('out/walk__mean_r*.npz')):
    z, m = sc.load(f)
    R_, bb, Tr, row = sc.refs('walking', m['sel'])
    h = max(1 / Tr, sc.DG)
    grp = sc.H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(R_, bb)])
    sh = {R_[i][0] for g in grp if len(g) > 1 for i in g}
    for nz in m['noises']:
        for part in ('hip', 'wrist'):
            S, B = z[f'{part}|flex|sv1|{nz}|0.0'], z[f'{part}|rigid|sv1|{nz}|0.0']
            for nm, sg, qt in (
                ('0.03 Hz', 0.03, True),
                ('0.06 Hz', 0.06, True),
                ('0.06 Hz, no 0.1 dB step', 0.06, False),
                ('0.12 Hz', 0.12, True),
                ('0.20 Hz', 0.2, True),
            ):
                s, b_ = [sc.smooth(sc.quant(v) if qt else v.astype(float), sg) for v in (S, B)]
                for (l, fr), (a, c) in zip(R_, bb):
                    if l[0] in 'BT' and l not in sh and 2.5 <= fr < 20:
                        rows.append((nm, m['contact'], m['rep'], part, sc.mode(s, b_, fr, a, c, h)['oi']))
d = pd.DataFrame(rows, columns=['sm', 'contact', 'rep', 'part', 'di'])
t = d.groupby(['sm', 'contact', 'rep', 'part']).di.mean().unstack()
t['gap'] = t.wrist - t.hip
for sm in t.index.levels[0]:
    R['smooth|' + sm] = {c: ci(t.loc[sm].loc[c].gap) for c in ('switch', 'mean')}
    print(sm, 'gap', R['smooth|' + sm])
json.dump(R, open('results/bandwidth.json', 'w'), indent=1)
