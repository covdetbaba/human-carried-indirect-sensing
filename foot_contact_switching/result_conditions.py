"""Damping, vibration level, and sensor noise on the baseline deck, index of each baseline mode, walking and standing together, and the other deck parameters (Table 5, Figs. 13 and 14, Sections 3.5 and 3.6)."""

from common import *
import pickle, scoring as sc, theory_spectra as T, solver as F, spectra as P

H, X = F.H, F.X
G = sc.G
R = {}
K['contact'] = K.contact.astype(str)
for c in ('set', 'part', 'label', 'sel', 'noise'):
    K[c] = K[c].astype(str)
TH = pickle.load(open('work/thresholds.pkl', 'rb'))
NAME = {'wrist': 'wrist', 'hip': 'hip', 'torso': 'trunk', 'hipM': 'two hips'}
A = band(K[K.set.isin(['walk', 'stand']) & K.contact.isin(['switch', 'mean']) & (K.tau == 0)]).copy()
A['det'] = 100.0 * (A.di >= [TH[s, p, 'sv1'] for s, p in zip(A.set, A.part)])


def pick(p, i):
    if i == X.BASE[p]:
        return A[(A.sel == '{}') & (A.noise == 'None')]
    if p == 'sens_noise':
        return A[(A.sel == '{}') & (A.noise == str(i))]
    return A[(A.sel == json.dumps({p: i})) & (A.noise == 'None')]


print(
    'A. index (mean and 95% confidence interval of five realizations) and detected modes (%), bending and torsional modes from 2.5 to 20 Hz'
)
for p, nm in (('deck_zeta', 'damping ratio'), ('bench_force_amps', 'shaker force'), ('sens_noise', 'sensor noise')):
    for i, v in enumerate(X.LEVELS[p]):
        x = pick(p, i)
        v = v[0] if isinstance(v, tuple) else (75.0 if v is None else v)
        t = []
        for s, c in (('walk', 'switch'), ('walk', 'mean'), ('stand', 'switch')):
            for q in ('wrist', 'hip', 'torso', 'hipM'):
                y = x[(x.set == s) & (x.contact == c) & (x.part == q)]
                if len(y):
                    r = ci(y.groupby('rep').di.mean())
                    R[f'{p}|{i}|{s}|{c}|{q}'] = dict(level=v, di=r, det=round(y.det.mean(), 1))
                    t.append(f'{s} {c} {NAME[q]} {r[0]:.1f}+-{r[1]:.1f} ({y.det.mean():.0f}%)')
        print(nm, v, '|', ' | '.join(t))
print('\nB. loss at the hip caused by switching, by damping ratio')
for i, v in enumerate(X.LEVELS['deck_zeta']):
    y = pick('deck_zeta', i)
    y = y[(y.set == 'walk') & (y.part == 'hip')].groupby(['contact', 'rep']).di.mean().unstack(0)
    R[f'loss|{i}'] = ci(y['mean'] - y['switch'])
    print(v, R[f'loss|{i}'])
print('\nC. modes at weak vibration (shaker force of 10, 30, and 60 N): index and detected share')
for i in (0, 1, 2, 4, 8):
    x = pick('bench_force_amps', i)
    for l in ('B2', 'T1', 'B3'):
        print(
            X.LEVELS['bench_force_amps'][i][0],
            l,
            ' | '.join(
                f'{s} {c} {NAME[q]} {y.di.mean():.0f} ({y.det.mean():.0f}%)'
                for s, c, q in (
                    ('walk', 'switch', 'wrist'),
                    ('walk', 'switch', 'hip'),
                    ('walk', 'mean', 'wrist'),
                    ('walk', 'mean', 'hip'),
                    ('stand', 'switch', 'wrist'),
                    ('stand', 'switch', 'hip'),
                )
                for y in [x[(x.set == s) & (x.contact == c) & (x.part == q) & (x.label == l)]]
            ),
        )
print(
    '\nD. deck motion by shaker force (from the records with average contact): power relative to 800 N (dB) and root mean square under the feet (m/s2)'
)
cfg = H.apply_gait_stage(P.sel_cfg({}))
NH = 14
T.NH = NH
fg = np.linspace(0.3, 64.3, 801)
Tm = {s: T.Tn(cfg, 'mean', s, fg)[NH] for s in ('wrist', 'hip')}
Ts = {s: T.Tn(cfg, 'switch', s, fg) for s in ('wrist', 'hip')}


def psd(c, i, part):
    n = 'base' if i == 8 else f'bench_force_amps={i}'
    v = np.mean([np.load(f'out/walk__{c}_r{r}_{n}.npz')[f'{part}|flex|z|None|0.0'].astype(float) for r in range(5)], 0)
    ok = np.isfinite(v)
    return np.interp(G, G[ok], v[ok])


deck = lambda i, s: np.maximum(psd('mean', i, s) - T.N0, 1e-9 * psd('mean', i, s)) / np.interp(G, fg, Tm[s])
B = dict(B1=(1.6, 2.05), B2=(7.128, 7.336), T1=(11.910, 12.622), B3=(15.765, 16.561))
D = {i: deck(i, 'wrist') for i in range(10)}
pw = lambda S, b: S[(G >= b[0]) & (G <= b[1])].sum()
for i in range(10):
    f = X.LEVELS['bench_force_amps'][i][0]
    Sh = deck(i, 'hip')
    rms = [float(np.sqrt(np.trapezoid(np.where(G >= lo, Sh, 0), G))) for lo in (0.3, 2.5)]
    r = {m: round(float(10 * np.log10(pw(D[i], b) / pw(D[8], b))), 1) for m, b in B.items()}
    R[f'level|{i}'] = dict(force=f, rms_all=round(rms[0], 4), rms_above_2p5=round(rms[1], 4), rel_800N=r)
    print(f, r, 'shaker force alone %.1f' % (20 * np.log10(f / 800)), 'rms 0.3-50 Hz %.3f, 2.5-50 Hz %.3f' % tuple(rms))
print('\nE. predicted sources of the power in the half-power band of each mode (theory, copies up to order 14)')
for i in (0, 1, 2, 4, 8):
    for s in ('wrist', 'hip'):
        Sd = deck(i, s)
        low = np.zeros(len(G))
        oth = np.zeros(len(G))
        for k, n in enumerate(range(-NH, NH + 1)):
            x = G - n
            c = np.where((x >= 0.3) & (x <= 50), np.interp(x, G, Sd) * np.interp(x, fg, Ts[s][k]), 0)
            if n == 0:
                un = c
            else:
                low += np.where(x < 2.5, c, 0)
                oth += np.where(x >= 2.5, c, 0)
        tot = un + low + oth + T.N0
        S1 = psd('switch', i, s)
        for m in ('B2', 'T1', 'B3'):
            q = (G >= B[m][0]) & (G <= B[m][1])
            z = [100 * v[q].sum() / tot[q].sum() for v in (un, low, oth)]
            R[f'source|{i}|{s}|{m}'] = dict(
                unshifted=round(z[0]),
                first_mode=round(z[1]),
                others=round(z[2]),
                noise=round(100 * T.N0 * q.sum() / tot[q].sum()),
                diff_db=round(float(10 * np.log10(tot[q].sum() / S1[q].sum())), 1),
            )
        print(X.LEVELS['bench_force_amps'][i][0], s, {m: R[f'source|{i}|{s}|{m}'] for m in ('B2', 'T1', 'B3')})
print('\nF. index of the baseline deck by mode')
b0 = K[
    (K.sel == '{}')
    & (K.noise == 'None')
    & (K.tau == 0)
    & K.set.isin(['walk', 'stand'])
    & K.contact.isin(['switch', 'mean'])
]
for l in ('B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3'):
    x = b0[(b0.label == l) & (b0.curve.astype(str) == ('y' if l == 'L1' else 'sv1'))]
    t = []
    for s, c in (('walk', 'switch'), ('walk', 'mean'), ('stand', 'switch')):
        for q in ('wrist', 'hip', 'torso', 'hipM'):
            y = x[(x.set == s) & (x.contact == c) & (x.part == q)]
            if len(y):
                r = ci(y.groupby('rep').di.mean(), 1)
                R[f'mode|{l}|{s}|{c}|{q}'] = r
                t.append(f'{s} {c} {NAME[q]} {r[0]:.0f}+-{r[1]:.0f}')
    print(l, ' | '.join(t))
print('\nG. share of mode-free frequencies above the threshold (%), by shaker force')
d = pd.read_pickle('work/scores.pkl')
for c in ('set', 'contact', 'part', 'sel', 'noise', 'curve', 'label'):
    d[c] = d[c].astype(str)
d = d[
    (d.label == 'none')
    & (d.tau == 0)
    & (d.curve == 'sv1')
    & d.set.isin(['walk', 'stand'])
    & d.contact.isin(['switch', 'mean'])
    & (d.noise == 'None')
]
for i in range(10):
    x = d[d.sel == ('{}' if i == 8 else json.dumps({'bench_force_amps': i}))]
    t = []
    for s, c in (('walk', 'switch'), ('walk', 'mean'), ('stand', 'switch')):
        for q in ('wrist', 'hip', 'torso', 'hipM'):
            y = x[(x.set == s) & (x.contact == c) & (x.part == q)]
            if len(y):
                r = round(100 * float((y.di >= TH[s, q, 'sv1']).mean()), 1)
                R[f'false|{i}|{s}|{c}|{q}'] = r
                t.append(f'{s} {c} {NAME[q]} {r}')
    print(X.LEVELS['bench_force_amps'][i][0], ' | '.join(t))
print(
    '\nH. walking and standing together: detected modes from 2.5 to 20 Hz (%), and share of mode-free frequencies above a threshold (%), in the 48 cases that include both'
)
kd = ['rep', 'case', 'part']
A['case'] = A.sel + '|' + A.noise
z = (
    A[A.contact == 'switch']
    .pivot_table(index=kd + ['label'], columns='set', values='det', aggfunc='first', observed=True)
    .dropna()
)
z['any'] = z[['walk', 'stand']].max(axis=1)
d['case'] = d.sel + '|' + d.noise
e = pd.read_pickle('work/scores.pkl')
for c in ('set', 'contact', 'part', 'sel', 'noise', 'curve', 'label'):
    e[c] = e[c].astype(str)
e = e[
    (e.label == 'none') & (e.tau == 0) & (e.curve == 'sv1') & e.set.isin(['walk', 'stand']) & (e.contact == 'switch')
].copy()
e['case'] = e.sel + '|' + e.noise
e['fr'] = e.f.astype(float).round(2)
e['up'] = 100.0 * (e.di >= [TH[s, p, 'sv1'] for s, p in zip(e.set, e.part)])
u = e.pivot_table(index=kd + ['fr'], columns='set', values='up', aggfunc='first', observed=True).dropna()
u['any'] = u[['walk', 'stand']].max(axis=1)
for q in ('hip', 'wrist', 'torso', 'hipM'):
    for nm, t in (('detected', z), ('false alarms', u)):
        y = t.xs(q, level='part')
        r = {k: ci(y[k].groupby('rep').mean(), 1) for k in ('walk', 'stand', 'any')}
        R[f'both|{nm}|{q}'] = dict(r, n=int(len(y) / 5), cases=int(y.index.get_level_values('case').nunique()))
        print(NAME[q], nm, R[f'both|{nm}|{q}'])
print('\nI. index by the other deck parameters (walking, alternating contact)')
for p in ('deck_E', 'deck_rho', 'deck_W', 'deck_t', 'deck_L', 'sec_I_set'):
    for i, v in enumerate(X.LEVELS[p]):
        x = pick(p, i)
        x = x[(x.set == 'walk') & (x.contact == 'switch')]
        n = x[(x.part == 'wrist') & (x.rep == 0)].label.nunique()
        r = {q: ci(x[x.part == q].groupby('rep').di.mean(), 1) for q in ('wrist', 'hip')}
        v = v[0] if isinstance(v, (tuple, list)) else v
        R[f'deck|{p}|{i}'] = dict(level=v, modes=int(n), **r)
        print(p, v, 'modes', n, r)
json.dump(R, open('results/conditions.json', 'w'), indent=1)
