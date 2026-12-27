"""False-alarm thresholds from the calibration decks and detected modes by position and activity (Sections 2.11 and 3.6, Fig. 15)."""

from common import *
import pickle

R = {}
d = pd.read_pickle('work/scores.pkl')
d['contact'] = d.contact.astype(str)
d = d[d.tau == 0]
N = d[d.label == 'none']
TH = {}
for act, cal, tst in (('walk', 'walkcal', 'walk'), ('stand', 'standcal', 'stand')):
    for part in ('wrist', 'hip', 'torso', 'hipM'):
        for cv in ('sv1', 'y'):
            c = N[(N.set == cal) & (N.part == part) & (N.curve == cv)]
            t = float(np.percentile(c.di, 95))
            g = [x.di.values for _, x in c.groupby('case', observed=True)]
            r = np.random.default_rng(0)
            bs = [np.percentile(np.concatenate([g[i] for i in r.integers(0, len(g), len(g))]), 95) for _ in range(1000)]
            n = N[(N.set == tst) & (N.contact == 'switch') & (N.part == part) & (N.curve == cv)]
            fa = [100 * (x.di >= t).mean() for _, x in n.groupby('rep')]
            TH[act, part, cv] = t
            R[f'thr|{act}|{part}|{cv}'] = dict(
                t=round(t, 1),
                ci=[round(float(v), 1) for v in np.percentile(bs, [2.5, 97.5])],
                decks=len(g),
                pts=len(c),
                fa=ci(fa, 1),
                ntest=len(n),
            )
            print(act, part, cv, R[f'thr|{act}|{part}|{cv}'])
pickle.dump(TH, open('work/thresholds.pkl', 'wb'))
old = {('walk', 'wrist'): 0, ('walk', 'hip'): 0, ('stand', 'wrist'): 0, ('stand', 'hip'): 0}
for k in old:
    n = N[(N.set == k[0]) & (N.contact == 'switch') & (N.part == k[1]) & (N.curve == 'sv1')]
    R[f'old|{k[0]}|{k[1]}'] = [
        round(100 * float((n.di >= 27.5).mean()), 1),
        round(100 * float((n.di >= 92.3).mean()), 2),
    ]
    print('old thresholds 27.5 / 92.3 accept', k, R[f'old|{k[0]}|{k[1]}'], '% of mode-free frequencies')
M = K[(K.tau == 0) & K.set.isin(['walk', 'stand'])].copy()
M['contact'] = M.contact.astype(str)
M = M[(M.contact == 'switch') & (M.fam.astype(str) != 'A')]
M['det'] = [x >= TH[s, p, c] for x, s, p, c in zip(M.di, M.set.astype(str), M.part.astype(str), M.curve.astype(str))]
print('\ndetected modes, %: mean ± 95% CI over five realizations')
rows = []
for lab in ('B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3', 'B5'):
    for s in ('walk', 'stand'):
        x = M[(M.label == lab) & (M.set == s)]
        o = {p: ci(100 * x[x.part == p].groupby('rep').det.mean(), 0) for p in ('hip', 'wrist', 'torso', 'hipM')}
        R[f'det|{lab}|{s}'] = dict(o, n=int(len(x) / 20))
        rows.append((lab, s, int(len(x) / 20), *[f'{v[0]:.0f} ± {v[1]:.0f}' for v in o.values()]))
print(pd.DataFrame(rows, columns=['mode', 'activity', 'cases', 'one hip', 'wrist', 'trunk', 'two hips']).to_string())
for lo, hi in ((2.5, 20), (20, 50)):
    for s in ('walk', 'stand'):
        x = band(M[M.set == s], lo, hi)
        o = {
            p: dict(
                det=ci(100 * x[x.part == p].groupby('rep').det.mean(), 1),
                di=ci(x[x.part == p].groupby('rep').di.mean(), 1),
            )
            for p in ('hip', 'wrist', 'torso', 'hipM')
        }
        R[f'detband|{lo}-{hi}|{s}'] = o
        print(lo, hi, s, o)
# either walking or standing detects the mode (same deck, same realization index)
q = M[M.part.isin(['wrist', 'torso', 'hip']) & (M.fam != 'A')]
q = q[q.case.astype(str).str.contains('walk_speed') == False]
z = q.groupby(['rep', 'case', 'label', 'part', 'set'], observed=True).det.first().unstack().dropna().astype(bool)
z['any'] = z.walk | z.stand
z = z.reset_index()
z = z[z.label.isin(['B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3'])]
print((100 * z.groupby(['part'], observed=True)[['walk', 'stand', 'any']].mean()).round(0))
t = z[z.part == 'wrist'].groupby('label', observed=True)[['walk', 'stand', 'any']].mean() * 100
print(t.round(0))
json.dump(R, open('results/detection.json', 'w'), indent=1)
