"""Scoring helpers: same formulas as human_di.obs_curve_device, vectorised smoothing and windowed loops; verified against the original below."""

import json, glob, os, re, numpy as np, pickle

G = np.linspace(0.3, 50.0, 750)
DG = G[1] - G[0]
TIE = 1e-9
SIG = 0.06


def smooth(y, sig=SIG):
    y = np.asarray(y, float)
    s = sig / DG
    r = max(1, int(np.ceil(3 * s)))
    k = np.arange(-r, r + 1)
    w = np.exp(-0.5 * (k / s) ** 2)
    n = len(y)
    ok = np.isfinite(y) & (y > 0)
    lg = np.where(ok, np.log10(np.where(ok, y, 1.0)), 0.0)
    J = np.clip(np.arange(n)[:, None] + k, 0, n - 1)
    m = ok[J]
    W = (w * m).sum(1)
    out = np.full(n, np.nan)
    g = ok & (W > 0)
    out[g] = 10.0 ** ((w * m * lg[J]).sum(1)[g] / W[g])
    return out


def quant(y):
    y = np.asarray(y, float)
    pk = np.nanmax(y)
    q = np.round(-10 * np.log10(y / pk) * 10)  # 0.1 dB steps, to 110 dB, as stored in the repository
    return pk * 10 ** (-(np.minimum(q, 1100) / 10.0) / 10.0)


def area(g, y, a, b):
    a = max(a, g[0])
    b = min(b, g[-1])
    if not b > a:
        return 0.0
    i, j = np.searchsorted(g, a, 'right'), np.searchsorted(g, b, 'left')
    x = np.concatenate(([a], g[i:j], [b]))
    v = np.concatenate(([np.interp(a, g, y)], y[i:j], [np.interp(b, g, y)]))
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(x)))


def mode(S, B, f, fL, fU, h):
    """returns dict(oi,F,Po,Pb,fh,G); S and B already smoothed"""
    g = G
    ef, eb = AREA(g, S, fL, fU), AREA(g, B, fL, fU)
    WL = max(g[0], min(fL, f - 2 * h))
    WU = min(g[-1], max(fU, f + 2 * h))
    r = dict(G=int(ef > eb), F=0.0, Po=0.0, Pb=0.0, fh=np.nan, oi=0.0)
    a, b = np.searchsorted(g, WL, 'left'), np.searchsorted(g, WU, 'right')
    K = np.arange(max(a, 1), min(b, len(g) - 1))
    K = K[(S[K] > S[K - 1] * (1 + TIE)) & (S[K] >= S[K + 1] * (1 - TIE))]
    if not len(K):
        return r
    w = WU - WL
    lo, hi = np.searchsorted(g, WL - 2 * w, 'left'), np.searchsorted(g, WU + 2 * w, 'right') - 1
    best = None
    for k in K:
        pk = S[k]
        j = k - 2
        sl = S[k - 1]
        while j >= lo and not S[j] > pk * (1 + TIE):
            sl = min(sl, S[j])
            j -= 1
        sr = S[k + 1]
        j = k + 2
        while j <= hi and not S[j] > pk * (1 + TIE):
            sr = min(sr, S[j])
            j += 1
        p = max(0.0, 1 - max(sl, sr) / pk)
        if best is None or p > Po * (1 + TIE) or (not Po > p * (1 + TIE) and pk > S[best] * (1 + TIE)):
            best, Po = k, p
    fh = g[best]
    d = abs(fh - f)
    e = (f - WL) if fh < f else (WU - f)
    F = 1.0 if d <= h else (max(0.0, 1 - (d - h) / (e - h)) if e > h else 0.0)
    Pb = max(0.0, 1 - B[best] / S[best])
    r.update(F=F, Po=Po, Pb=Pb, fh=fh, oi=100 * r['G'] * (F * Po * Pb) ** (1 / 3))
    return r


import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('REPO', os.path.dirname(HERE))
_a = sys.argv
sys.argv = ['x']
sys.path.insert(0, REPO + '/src')
os.environ['OMP_NUM_THREADS'] = '1'
import human_di as H

sys.argv = _a
AREA = H._curve_area
R = REPO + '/data/explorer_%s.json'
REF = {}
for m in ('walking', 'standing'):
    REF[m] = {json.dumps(r['sel'], sort_keys=True): r for r in json.load(open(R % m))['runs']}


def refs(mode_, sel):
    r = REF[mode_][json.dumps(sel, sort_keys=True)]
    return [tuple(x) for x in r['refs']], [tuple(b) for b in r['bands']], r['Tres'], r


def load(f):
    z = np.load(f)
    return z, json.loads(str(z['meta']))


if __name__ == '__main__':
    import time, spectra as P

    P.X._init()
    t = time.time()
    mx = 0
    n = 0
    mo = 0
    for f in sorted(glob.glob('out/walk__switch_r0_*.npz'))[:45] + sorted(glob.glob('out/walk__both_r2_*.npz'))[:10]:
        z, m = load(f)
        R_, b, T, row = refs('walking', m['sel'])
        h = max(1 / T, DG)
        for part, dev in (('wrist', 'watch'), ('hip', 'phone')):
            S0, B0 = z[f'{part}|flex|sv1|None|0.0'], z[f'{part}|rigid|sv1|None|0.0']
            o = H.obs_curve_device(G, P.quant(S0.astype(float)), P.quant(B0.astype(float)), R_, b, T)[0]
            S, B = smooth(quant(S0)), smooth(quant(B0))
            for (l, fr), (a, c) in zip(R_, b):
                q = mode(S, B, fr, a, c, h)
                mx = max(mx, abs(H.obs_oi(q['oi'] / 100) - o[l]['oi']))
                n += 1
                if m['contact'] == 'switch' and m['rep'] == 0:
                    mo = max(mo, abs(row[dev]['pmode'][l]['oi'] - o[l]['oi']))
    print(
        n,
        'mode scores; largest difference: my scorer vs original scorer',
        mx,
        '| new run (rep 0) vs stored index',
        mo,
        '| %.1f s' % (time.time() - t),
    )
