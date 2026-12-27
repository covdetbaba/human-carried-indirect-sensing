"""Second batch: contact factor held at its stride average (same mean coupling, no switching), calibration decks for walking and standing, dose."""

import sys, os, json, time, numpy as np
import run_walk_stand as Q, spectra as P, solver as F
from multiprocessing import Pool

H, X = F.H, F.X
OUT = Q.OUT
K8 = Q.K8
RC = {}


def job(a):
    if 'hv' not in X._W:
        X._init()
    fn = OUT + f"{a['set']}__{a['name']}.npz"
    if os.path.exists(fn):
        return a['name'], 'skip', 0
    t = time.time()
    c = a['contact']
    F.CONTACT = {'switch': None}.get(c, c) if isinstance(c, str) else tuple(c)
    over = dict(a.get('over') or {})
    over['rep_seed'] = a['rep']
    cfg = P.sel_cfg(a['sel'], a['mode'], over)
    S = list(cfg['sensors']) + ['torso']
    ens = F.run_ensemble(cfg, S)
    F.CONTACT = None
    rk = H.background_key(cfg)
    if RC.get('k') != rk:
        RC.clear()
        RC['k'] = rk
        RC['e'] = F.run_ensemble(H.rigid_twin_cfg(cfg), S)
        RC['d'] = {}
    rig = RC['e']
    res = {}
    meta = dict(a)
    meta['fe'] = [float(f) for f in ens['fe_freqs']]
    meta['labels'] = list(ens['mode_labels'])
    meta['ray'] = {k: float(v) for k, v in ens['rayleigh'].items()}
    for nz in a.get('noises') or [None]:
        nv = None if nz is None else (X.LEVELS['sens_noise'][nz] or None)
        for ts in a.get('taus') or [0.0]:
            o = P.spectra(
                cfg,
                ens,
                rig,
                noise=nv,
                tau_sigma=ts,
                tau_seed=17,
                rcache=RC['d'].setdefault((nz, ts), {}),
                extra=('torso', 'hipM') if a.get('extra') and ts == 0 else (),
            )
            for k, v in o.items():
                res['|'.join(k) + f'|{nz}|{ts}'] = v.astype(np.float32)
    np.savez(fn + '.tmp.npz', meta=json.dumps(meta), **res)
    os.replace(fn + '.tmp.npz', fn)
    return a['name'], 'ok', time.time() - t


def jobs():
    A = Q.jobs()
    nm = Q.nm
    out = {}
    out['walkM'] = [
        dict(j, name=j['name'].replace('both_', 'mean_'), contact='mean')
        for j in A['walk']
        if j['name'].startswith('both_')
    ]
    out['bodyM'] = [
        dict(j, name=j['name'].replace('both_', 'mean_'), contact='mean')
        for j in A['body']
        if j['name'].startswith('both_')
    ]
    out['smallM'] = [
        dict(j, name=j['name'].replace('both_', 'mean_'), contact='mean')
        for j in A['small']
        if j['set'] == 'stiffwalk' and j['name'].startswith('both_')
    ]
    out['smallM'] += [
        dict(set='doseM', name=f'd{int(100*d)}_r{rep}', sel={}, mode='walking', rep=rep, contact=('dose', d))
        for d in (0.25, 0.5, 0.75)
        for rep in range(5)
    ]
    out['standcal'] = [dict(j, extra=True) for j in A['standcal']]
    W = {json.dumps(r['sel'], sort_keys=True) for r in json.load(open(F.REPO + '/data/explorer_walking.json'))['runs']}
    assert all(json.dumps(j['sel'], sort_keys=True) in W for j in A['standcal'])
    out['walkcal'] = [
        dict(set='walkcal', name=nm(j['sel']), sel=j['sel'], mode='walking', rep=0, contact='switch', extra=True)
        for j in A['standcal']
    ]
    out['left'] = A['left']
    for k in ('small', 'body'):
        out[k] = A[k]
    return out


if __name__ == '__main__':
    A = jobs()
    print({k: len(v) for k, v in A.items()}, flush=True)
    L = sum((A[k] for k in sys.argv[1:]), [])
    t = time.time()
    with Pool(2) as p:
        for i, r in enumerate(p.imap_unordered(job, L)):
            if i % 10 == 0 or r[1] != 'ok':
                print(i, r[0], r[1], round(r[2], 1), 'elapsed %.0f' % (time.time() - t), flush=True)
    print('DONE %.0f s' % (time.time() - t), flush=True)
