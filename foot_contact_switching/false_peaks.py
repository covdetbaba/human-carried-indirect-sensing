"""False peaks: score the frequencies up to six stride frequencies away from the modes, where no mode exists."""

import pandas as pd, numpy as np, json, scoring as sc, score_all as tab, glob
from scipy import stats

fp = {0: 1.55, 1: 1.775, 2: 2.0, 3: 2.225, 4: 2.45}
rows = []
for f in sorted(glob.glob('out/walk__*.npz')):
    z, m = sc.load(f)
    if m['contact'] == 'left':
        continue
    s = m['sel']
    R_, b, T, row = sc.refs('walking', s)
    h = max(1 / T, sc.DG)
    fs = fp[s.get('walk_speed', 2)] / 2
    fe, aM, bK = tab.fe_all(s)
    fe = np.array(fe)
    zt = lambda x: aM / (4 * np.pi * x) + bK * np.pi * x
    hb = zt(fe) * fe
    grp = sc.H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(R_, b)])
    sh = {R_[i][0] for g in grp if len(g) > 1 for i in g}
    for nz in m['noises']:
        for part in ('wrist', 'hip', 'torso', 'hipM'):
            k = f'{part}|flex|sv1|{nz}|0.0'
            if k not in z.files:
                continue
            S, B = sc.smooth(sc.quant(z[k])), sc.smooth(sc.quant(z[k.replace('flex', 'rigid')]))
            for l, fr in R_:
                if l in sh or l[0] not in 'BT' or fr > 20:
                    continue
                for n in (-2, -1, 1, 2, 3, 4, 5, 6):
                    f0 = fr + n * fs
                    if f0 < 1:
                        continue
                    w = zt(f0) * f0
                    lo, hi = min(f0 - w, f0 - 2 * h), max(f0 + w, f0 + 2 * h)
                    free = not np.any((lo < fe + hb) & (hi > fe - hb))
                    q = sc.mode(S, B, f0, f0 - w, f0 + w, h)
                    rows.append(
                        (
                            m['contact'],
                            m['rep'],
                            json.dumps(s, sort_keys=True) + str(nz),
                            part,
                            l,
                            fr,
                            n,
                            free,
                            q['oi'],
                            q['Po'],
                        )
                    )
d = pd.DataFrame(rows, columns=['contact', 'rep', 'case', 'part', 'label', 'f', 'n', 'free', 'di', 'Po'])
d.to_pickle('work/false_peaks.pkl')
import pickle

TH = pickle.load(open('work/thresholds.pkl', 'rb'))
d['fa'] = [x >= TH['walk', p, 'sv1'] for x, p in zip(d.di, d.part)]
x = d[d.free]
print(
    x.groupby(['n', 'part', 'contact'])
    .agg(di=('di', 'mean'), fa=('fa', lambda v: 100 * v.mean()), n_=('di', 'size'))
    .unstack()
    .round(1)
    .to_string()
)
