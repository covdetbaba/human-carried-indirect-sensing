"""Detection with single sensors: every sensor is scored separately, and the results of the left and right sensors are averaged afterwards.
Thresholds, false-alarm rates by frequency band, detected modes by position and activity, equal record length, and false peaks.
"""

import glob, json, pickle, numpy as np, pandas as pd, scoring as sc, score_all as tab
from multiprocessing import Pool
from common import ci

DEV = dict(hip=('hipL', 'hipR'), wrist=('wristL', 'wristR'), torso=('torso',), hipM=('hipM',))
NAME = dict(hip='one hip', wrist='wrist', torso='trunk', hipM='two hips')
PACE = {0: 1.55, 1: 1.775, 2: 2.0, 3: 2.225, 4: 2.45}
ACT = dict(walk=('walk', 'full'), stand=('stand', 'full'), short=('stand', 'short'))
COL = ['set', 'contact', 'rep', 'case', 'length', 'part', 'curve', 'label', 'fam', 'f', 'di']


def one(f):
    z, m = sc.load(f)
    refs, bands, T0, row = sc.refs(m['mode'], m['sel'])
    grp = sc.H.obs_peak_groups([(fr, a, c) for (l, fr), (a, c) in zip(refs, bands)])
    shared = {refs[i][0] for g in grp if len(g) > 1 for i in g}
    fe, aM, bK = tab.fe_all(m['sel'])
    fe = np.array(fe)
    zeta = lambda x: aM / (4 * np.pi * x) + bK * np.pi * x
    hb = zeta(fe) * fe
    rows, side = [], []
    for key in z.files:
        if key == 'meta' or '|flex|' not in key:
            continue
        v, part, _, cv, nz = key.split('|')
        T = T0 if v == 'full' else m['Tshort']
        h = max(1 / T, sc.DG)
        S, B = sc.smooth(sc.quant(z[key])), sc.smooth(sc.quant(z[key.replace('|flex|', '|rigid|')]))
        base = (m['set'], m['contact'], m['rep'], json.dumps(m['sel'], sort_keys=True) + '|' + nz, v, part, cv)
        for (l, fr), (a, c) in zip(refs, bands):
            if l not in shared and l[0] != 'A' and cv == ('y' if l[0] == 'L' else 'sv1'):
                rows.append(base + (l, l[0], fr, sc.mode(S, B, fr, a, c, h)['oi']))
        for f0, w in tab.free(m['sel'], T):
            rows.append(base + ('none', '-', f0, sc.mode(S, B, f0, f0 - w, f0 + w, h)['oi']))
        if m['set'] != 'walk' or cv != 'sv1':
            continue
        fs = PACE[m['sel'].get('walk_speed', 2)] / 2
        for l, fr in refs:
            if l in shared or l[0] not in 'BT' or fr > 20:
                continue
            for n in ((-1, 1) if fr >= 2.5 else ()) + ((2, 3, 4) if l == 'B1' else ()):
                f0 = fr + n * fs
                if f0 < 1:
                    continue
                w = zeta(f0) * f0
                lo, hi = min(f0 - w, f0 - 2 * h), max(f0 + w, f0 + 2 * h)
                if not np.any((lo < fe + hb) & (hi > fe - hb)):
                    side.append(base + (l, l[0], n, sc.mode(S, B, f0, f0 - w, f0 + w, h)['oi']))
    return rows, side


if __name__ == '__main__':
    with Pool(2) as p:
        L = p.map(one, sorted(f for f in glob.glob('out3/*.npz') if 'tmp' not in f), chunksize=4)
    d = pd.DataFrame([r for x in L for r in x[0]], columns=COL)
    s = pd.DataFrame([r for x in L for r in x[1]], columns=COL)
    d.to_pickle('work/scores_single.pkl')
    R, TH = {}, {}
    print('A. thresholds (95th percentile of the index at mode-free frequencies of the calibration decks)')
    for act, cal, v in (('walk', 'walkcal', 'full'), ('stand', 'standcal', 'full'), ('short', 'standcal', 'short')):
        for k in DEV:
            for cv in ('sv1', 'y'):
                c = d[(d.set == cal) & (d.length == v) & (d.label == 'none') & (d.curve == cv) & d.part.isin(DEV[k])]
                TH[act, k, cv] = float(np.percentile(c.di, 95))
                R[f'threshold|{act}|{k}|{cv}'] = dict(t=round(TH[act, k, cv], 1), values=len(c))
            print(act, NAME[k], R[f'threshold|{act}|{k}|sv1'])
    pickle.dump(TH, open('work/thresholds_single.pkl', 'wb'))

    def get(act, k, contact='switch', known=True, src=d):
        st, v = ACT[act]
        x = src[(src.set == st) & (src.length == v) & (src.contact == contact) & src.part.isin(DEV[k])]
        if src is d:
            x = x[(x.label != 'none') == known]
        return x.assign(det=100.0 * (x.di.values >= np.array([TH[act, k, c] for c in x.curve])))

    band = lambda x, lo, hi: x[(x.f >= lo) & (x.f < hi) & x.fam.isin(['B', 'T'])]
    print('\nB. detected bending and torsional modes (%), mean and 95% confidence interval of five realizations')
    for act in ACT:
        for lo, hi in ((2.5, 20), (20, 50)):
            r = {k: ci(band(get(act, k), lo, hi).groupby('rep').det.mean(), 1) for k in DEV}
            R[f'detected|{act}|{lo}-{hi}'] = r
            print(act, f'{lo}-{hi} Hz', r)
    print('\nC. detected share of each mode (%)')
    for act in ACT:
        for l in ('B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3'):
            r = {}
            for k in DEV:
                x = get(act, k)
                r[k] = ci(x[x.label == l].groupby('rep').det.mean(), 0)
            R[f'mode|{act}|{l}'] = r
            print(act, l, r)
    print('\nD. false-alarm rate at mode-free frequencies of the test cases (%)')
    for act in ACT:
        for lo, hi in ((0, 50), (2.5, 20), (20, 50)):
            r = {}
            for k in DEV:
                x = get(act, k, known=False)
                r[k] = ci(x[(x.curve == 'sv1') & (x.f >= lo) & (x.f < hi)].groupby('rep').det.mean(), 1)
            R[f'false|{act}|{lo}-{hi}'] = r
            print(act, f'{lo}-{hi} Hz', r)
    print('\nE. index between 2.5 and 20 Hz')
    for c in ('switch', 'mean'):
        w, h = [band(get('walk', k, c), 2.5, 20).groupby('rep').di.mean() for k in ('wrist', 'hip')]
        R[f'index|{c}'] = dict(wrist=ci(w, 1), hip=ci(h, 1), gap=ci(w - h, 1))
        print(c, R[f'index|{c}'])
    print(
        '\nF. same 48 cases: walking, standing with full records, and standing with records as long as the walking records'
    )
    same = set(d[d.set == 'stand'].case)
    for k in DEV:
        for act in ACT:
            x = get(act, k)
            x = x[x.case.isin(same)]
            r = {'2.5-20 Hz': ci(band(x, 2.5, 20).groupby('rep').det.mean(), 1)}
            for l in ('B2', 'T1', 'B3'):
                r[l] = ci(x[x.label == l].groupby('rep').det.mean(), 1)
            R[f'same_cases|{act}|{k}'] = r
            print(NAME[k], act, r)
    print('\nG. walking and standing together (%)')
    for k in DEV:
        for known in (True, False):
            x = pd.concat([get(a, k, known=known) for a in ('walk', 'stand')])
            x = band(x, 2.5, 20) if known else x[x.curve == 'sv1']
            x = x.assign(point=x.label if known else x.f.round(2).astype(str))
            z = x.pivot_table(
                index=['rep', 'case', 'part', 'point'], columns='set', values='det', aggfunc='first'
            ).dropna()
            z['either'] = z.max(axis=1)
            r = {c: ci(z[c].groupby('rep').mean(), 1) for c in ('walk', 'stand', 'either')}
            R[f'together|{"modes" if known else "false"}|{k}'] = r
            print(NAME[k], 'modes' if known else 'false alarms', r)
    print('\nH. weak vibration: number of detections among the realizations and sensors, and false alarms (%)')
    for i, force in ((0, 10), (1, 30)):
        c = json.dumps({'bench_force_amps': i}) + '|None'
        for act in ('walk', 'stand'):
            for k in DEV:
                x = get(act, k)
                x = x[x.case == c]
                y = get(act, k, known=False)
                y = y[(y.case == c) & (y.curve == 'sv1')]
                n = {l: f'{int((x[x.label == l].det > 0).sum())} of {int((x.label == l).sum())}' for l in ('T1', 'B3')}
                print(f'{force} N', act, NAME[k], n, 'false alarms %.1f' % y.det.mean())
    print('\nI. share of index values above the threshold at multiples of the stride frequency from a mode (%)')
    cols = [('switch', k) for k in DEV] + [('mean', 'hip'), ('mean', 'wrist')]
    for nm, sel in (('one', (-1, 1)), ('two', (2,)), ('three', (3,)), ('four', (4,)), ('all', None)):
        r = {}
        for c, k in cols:
            if sel is None:
                x = get('walk', k, c, known=False)
                x = x[x.curve == 'sv1']
            else:
                x = get('walk', k, c, src=s)
                x = x[x.f.isin(sel)]
            r[f'{c}|{k}'] = round(float(x.det.mean()), 1)
            r['points'] = int(len(x) / 5 / len(DEV[k]))
        R[f'false_peaks|{nm}'] = r
        print(nm, r)
    json.dump(R, open('results/single_sensors.json', 'w'), indent=1)
