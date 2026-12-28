"""Theory against simulation for all decks and realizations: spectra (dB) and index, vertical axis."""

import numpy as np, scoring as sc, theory_spectra as T, solver as F, spectra as P, json, glob, pandas as pd, pickle
from common import ci

H, X = F.H, F.X
G = sc.G
NH = T.NH
fg = np.linspace(0.3, 58.3, int(round(58 / sc.DG)) + 1)
C = {}
rows = []
sp = []


def TT(cfg, seg):
    k = (cfg['pacing_freq'], cfg['duty_factor'], seg)
    if k not in C:
        C[k] = (T.Tn(cfg, 'mean', seg, fg)[NH], T.Tn(cfg, 'switch', seg, fg))
    return C[k]


def fill(v):
    v = v.astype(float)
    ok = np.isfinite(v)
    return np.interp(G, G[ok], v[ok])


for f in sorted(glob.glob('out/walk__switch_r*.npz')):
    z, m = sc.load(f)
    zm = np.load(f.replace('switch', 'mean'))
    sel = m['sel']
    cfg = H.apply_gait_stage(P.sel_cfg(sel))
    fs = 0.5 * cfg['pacing_freq']
    R_, b, Tr, row = sc.refs('walking', sel)
    h = max(1 / Tr, sc.DG)
    grp = H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(R_, b)])
    sh = {R_[i][0] for g in grp if len(g) > 1 for i in g}
    for seg in ('hip', 'wrist'):
        Tm, Ts = TT(cfg, seg)
        S1 = fill(z[f'{seg}|flex|z|None|0.0'])
        S0 = fill(zm[f'{seg}|flex|z|None|0.0'])
        N0 = T.N0
        Sc = np.maximum(S0 - N0, 1e-9 * S0) / np.interp(G, fg, Tm)
        pr = np.full(len(G), N0)
        for i, n in enumerate(range(-NH, NH + 1)):
            x = G - n * fs
            pr += np.where((x >= 0.3) & (x <= 50), np.interp(x, G, Sc) * np.interp(x, fg, Ts[i]), 0)
        ca = N0 + np.interp(G, fg, Ts[NH]) * Sc
        k = (G >= 2.5) & (G <= 45)
        e = 10 * np.log10(pr[k] / S1[k])
        ec = 10 * np.log10(ca[k] / S1[k])
        sp.append((m['name'], m['rep'], seg, e.mean(), np.sqrt((e**2).mean()), np.sqrt((ec**2).mean())))
        B = sc.smooth(sc.quant(fill(z[f'{seg}|rigid|z|None|0.0'])))
        Q = [sc.smooth(sc.quant(v)) for v in (S1, S0, pr)]
        for (l, fr), (a, c) in zip(R_, b):
            if l[0] in 'BT' and l not in sh:
                rows.append((m['name'], m['rep'], seg, l, fr) + tuple(sc.mode(q, B, fr, a, c, h)['oi'] for q in Q))
s = pd.DataFrame(sp, columns=['name', 'rep', 'seg', 'bias', 'rms', 'rms_nosidebands'])
d = pd.DataFrame(rows, columns=['name', 'rep', 'seg', 'label', 'f', 'sim', 'const', 'pred'])
d.to_pickle('work/theory_di.pkl')
s.to_pickle('work/theory_db.pkl')
R = {}
for seg in ('hip', 'wrist'):
    x = s[s.seg == seg]
    R[f'db|{seg}'] = dict(
        rms_median=round(x.rms.median(), 2),
        rms_max=round(x.rms.max(), 2),
        bias=round(x.bias.mean(), 2),
        rms_nosidebands=round(x.rms_nosidebands.median(), 2),
        n=len(x),
    )
    print(seg, R[f'db|{seg}'])
    y = d[(d.seg == seg) & (d.f >= 2.5) & (d.f < 20)]
    R[f'di|{seg}'] = dict(
        sim=ci(y.groupby('rep').sim.mean()),
        const=ci(y.groupby('rep')['const'].mean()),
        pred=ci(y.groupby('rep').pred.mean()),
        mae=round((y.pred - y.sim).abs().mean(), 1),
        mae_const=round((y['const'] - y.sim).abs().mean(), 1),
        r=round(np.corrcoef(y.pred, y.sim)[0, 1], 2),
        n=len(y),
    )
    print(R[f'di|{seg}'])
json.dump(R, open('results/theory.json', 'w'), indent=1)
