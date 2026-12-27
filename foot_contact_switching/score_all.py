"""Score every spectrum: known modes and mode-free frequencies. Output: scores.pkl (pandas)."""

import scoring as sc, glob, json, sys, os, numpy as np, pandas as pd, pickle
from multiprocessing import Pool

G, DG = sc.G, sc.DG
ST = ('deck_E', 'deck_rho', 'sec_I_set', 'deck_zeta', 'deck_L', 'deck_W', 'deck_t')


def fe_all(sel, cache={}):
    k = json.dumps({p: sel[p] for p in ST if p in sel}, sort_keys=True)
    if k not in cache:
        import spectra as P

        if 'hv' not in P.X._W:
            P.X._init()
        B = sc.H.build_deck(P.sel_cfg({p: sel[p] for p in ST if p in sel}))
        fe = [float(f) for f in B['freqs']] + [float(m[0]) for m in B.get('more', [])]
        cache[k] = (fe, float(B['rayleigh']['alphaM']), float(B['rayleigh']['betaK']))
    return cache[k]


def free(sel, T):
    """mode-free test frequencies (0.5 Hz steps) with a half-power band of the width a mode would have there"""
    fe, aM, bK = fe_all(sel)
    fe = np.array(fe)
    z = lambda f: aM / (4 * np.pi * f) + bK * np.pi * f
    hb = z(fe) * fe
    h = max(1 / T, DG)
    out = []
    for f0 in np.arange(1.0, 49.0, 0.5):
        b = z(f0) * f0
        lo, hi = min(f0 - b, f0 - 2 * h), max(f0 + b, f0 + 2 * h)
        if not np.any((lo < fe + hb) & (hi > fe - hb)):
            out.append((f0, b))
    return out


def one(f):
    z, m = sc.load(f)
    R_, b, T, row = sc.refs(m['mode'], m['sel'])
    h = max(1 / T, DG)
    grp = sc.H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(R_, b)])
    shared = {R_[i][0] for g in grp if len(g) > 1 for i in g}
    nf = free(m['sel'], T)
    rows = []
    for key in z.files:
        if key == 'meta' or '|flex|' not in key:
            continue
        part, _, cv, nz, tau = key.split('|')
        S, B = sc.smooth(sc.quant(z[key])), sc.smooth(sc.quant(z[key.replace('|flex|', '|rigid|')]))
        base = (
            m['set'],
            str(m['contact']),
            m['rep'],
            m['name'],
            json.dumps(m['sel'], sort_keys=True),
            nz,
            float(tau),
            part,
            cv,
            m['mode'],
        )
        for (l, fr), (a, c) in zip(R_, b):
            q = sc.mode(S, B, fr, a, c, h)
            rows.append(base + (l, l[0], fr, l in shared, q['oi'], q['F'], q['Po'], q['Pb'], q['G'], q['fh']))
        if float(tau) == 0 or cv == 'sv1':
            for f0, w in nf:
                q = sc.mode(S, B, f0, f0 - w, f0 + w, h)
                rows.append(base + ('none', '-', f0, False, q['oi'], q['F'], q['Po'], q['Pb'], q['G'], q['fh']))
    return rows


COL = [
    'set',
    'contact',
    'rep',
    'name',
    'sel',
    'noise',
    'tau',
    'part',
    'curve',
    'mode_',
    'label',
    'fam',
    'f',
    'shared',
    'di',
    'F',
    'Po',
    'Pb',
    'G',
    'fh',
]
if __name__ == '__main__':
    pat = sys.argv[1:] or ['walk', 'stand', 'body', 'doseM', 'arm', 'stiffwalk', 'pelvis', 'walkcal', 'standcal']
    fs = sorted(f for p in pat for f in glob.glob(f'out/{p}__*.npz') if 'tmp' not in f)
    old = pd.read_pickle('work/scores.pkl') if os.path.exists('work/scores.pkl') else None
    done = set(zip(old['set'], old['name'])) if old is not None else set()
    fs = [f for f in fs if tuple(os.path.basename(f)[:-4].split('__')) not in done]
    print(len(fs), 'new files', flush=True)
    if fs:
        with Pool(2) as p:
            L = [r for x in p.imap_unordered(one, fs, chunksize=4) for r in x]
        d = pd.DataFrame(L, columns=COL)
        d['case'] = d.sel + '|' + d.noise
        d = pd.concat([old, d], ignore_index=True) if old is not None else d
        d = d.astype(
            {
                c: 'category'
                for c in ('set', 'contact', 'name', 'sel', 'noise', 'part', 'curve', 'mode_', 'label', 'fam', 'case')
            }
        )
        d.to_pickle('work/scores.pkl')
    else:
        d = old
    print(d.groupby(['set', 'contact']).name.nunique())
