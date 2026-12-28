"""Third batch: spectra of every single sensor (left and right side separately) for walking with alternating and average contact, standing, and the calibration decks. The standing records are also evaluated after they are cut to the length of the walking records on the same deck."""

import sys, os, json, time, numpy as np
import run_walk_stand as Q, run_controls as C, spectra as P, solver as F, scoring as sc
from multiprocessing import Pool

H, X = F.H, F.X
OUT = F.HERE + '/out3/'
PARTS = ('wristL', 'wristR', 'hipL', 'hipR', 'torso', 'hipM')
P.SENS = []


def cut(ens, T):
    """keep the first T seconds of every record"""
    o = dict(ens)
    o['passes'] = []
    for p in ens['passes']:
        n = int(round(T * p['fs']))
        q = dict(p)
        q['clean3'] = {s: {a: v[:n].copy() for a, v in c.items()} for s, c in p['clean3'].items()}
        q['tau'] = p['tau'][:n]
        o['passes'].append(q)
    return o


def job(group):
    """cases of one group share the walk on the rigid floor"""
    if 'hv' not in X._W:
        X._init()
    t = time.time()
    todo = [a for a in group if not os.path.exists(OUT + f"{a['set']}__{a['name']}.npz")]
    rig = None
    cache = {}
    for a in todo:
        over = dict(a.get('over') or {})
        over['rep_seed'] = a['rep']
        cfg = P.sel_cfg(a['sel'], a['mode'], over)
        S = list(cfg['sensors']) + ['torso']
        F.CONTACT = {'switch': None}.get(a['contact'], a['contact'])
        ens = F.run_ensemble(cfg, S)
        F.CONTACT = None
        if rig is None:
            rig = F.run_ensemble(H.rigid_twin_cfg(cfg), S)
        V = {'full': (ens, rig)}
        meta = {k: a[k] for k in ('set', 'name', 'sel', 'mode', 'rep', 'contact')}
        if a['mode'] == 'standing':
            meta['Tshort'] = T = sc.refs('walking', a['sel'])[2]
            V['short'] = (cut(ens, T), cut(rig, T))
        res = {}
        for v, (e, r) in V.items():
            for nz in a.get('noises') or [None]:
                nv = None if nz is None else (X.LEVELS['sens_noise'][nz] or None)
                o = P.spectra(cfg, e, r, noise=nv, rcache=cache.setdefault((v, nz), {}), extra=PARTS)
                for k, y in o.items():
                    if k[0] in PARTS and k[2] in ('sv1', 'y'):
                        res['|'.join((v,) + k) + f'|{nz}'] = y.astype(np.float32)
        fn = OUT + f"{a['set']}__{a['name']}.npz"
        np.savez(fn + '.tmp.npz', meta=json.dumps(meta), **res)
        os.replace(fn + '.tmp.npz', fn)
    return group[0]['name'], len(todo), time.time() - t


def groups():
    A, B = Q.jobs(), C.jobs()
    mean = {j['name']: j for j in B['walkM']}
    walk = [j for j in A['walk'] if j['contact'] == 'switch']
    return (
        [[j] for j in B['walkcal'] + B['standcal']]
        + [[j, mean[j['name'].replace('switch_', 'mean_')]] for j in walk]
        + [[j] for j in A['stand']]
    )


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    G = groups()
    t = time.time()
    with Pool(2) as p:
        for i, r in enumerate(p.imap_unordered(job, G)):
            if i % 10 == 0:
                print(i, 'of', len(G), r[0], 'elapsed %.0f s' % (time.time() - t), flush=True)
    print('DONE %.0f s' % (time.time() - t), flush=True)
