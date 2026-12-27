"""Simulate walking with alternating, two-foot, and one-foot contact, standing, random body parameters, arm frequencies, and the stiff leg.

Usage: python run_walk_stand.py walk stand body small left standcal"""

import sys, os, json, time, numpy as np, itertools
import solver as F, spectra as P
from multiprocessing import Pool

H, X, R = F.H, F.X, F.REPO
OUT = F.HERE + '/out/'
os.makedirs(OUT, exist_ok=True)
K8 = dict(k_leg=1.6e5, c_leg=1400 * 8**0.5)
KEYS = [
    'k_leg',
    'c_leg',
    'k_spine',
    'c_spine',
    'k_arm',
    'c_arm',
    'k_leg_x',
    'c_leg_x',
    'k_leg_y',
    'c_leg_y',
    'k_spine_x',
    'c_spine_x',
    'k_spine_y',
    'c_spine_y',
    'k_arm_x',
    'c_arm_x',
    'k_arm_y',
    'c_arm_y',
]
RC = {}


def job(a):
    """a: dict(set,name,sel,mode,rep,contact,over,noises=[sel index or None],taus=[...])"""
    if 'hv' not in X._W:
        X._init()
    fn = OUT + f"{a['set']}__{a['name']}.npz"
    if os.path.exists(fn):
        return a['name'], 'skip', 0
    t = time.time()
    F.CONTACT = {'switch': None, 'both': 'both', 'left': 'left'}.get(a['contact'], a['contact'])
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
                extra=(
                    ('torso', 'hipM')
                    if (ts == 0 and a['contact'] == 'switch' and a['set'] in ('walk', 'stand'))
                    else ()
                ),
            )
            for k, v in o.items():
                res['|'.join(k) + f'|{nz}|{ts}'] = v.astype(np.float32)
    np.savez(fn + '.tmp.npz', meta=json.dumps(meta), **res)
    os.replace(fn + '.tmp.npz', fn)
    return a['name'], 'ok', time.time() - t


def nm(s):
    return 'base' if not s else '+'.join(f'{k}={v}' for k, v in s.items())


def jobs():
    W = [r['sel'] for r in json.load(open(R + '/data/explorer_walking.json'))['runs']]
    S = json.load(open(R + '/data/explorer_standing.json'))['runs']
    one = lambda L: [s for s in L if len(s) <= 1 and 'sens_noise' not in s]
    nz = [None] + [i for i in range(8) if i != 1]
    J = []
    J1 = []
    for rep in range(5):
        for c in ('switch', 'both'):
            for s in one(W):
                J1.append(
                    dict(
                        set='walk',
                        name=f'{c}_r{rep}_{nm(s)}',
                        sel=s,
                        mode='walking',
                        rep=rep,
                        contact=c,
                        noises=nz if not s else [None],
                        taus=[0.0, 0.01, 0.02, 0.04] if rep == 0 else [0.0],
                    )
                )
    ST = [r['sel'] for r in S]
    J2 = [
        dict(
            set='stand',
            name=f'r{rep}_{nm(s)}',
            sel=s,
            mode='standing',
            rep=rep,
            contact='switch',
            over=K8,
            noises=nz if not s else [None],
        )
        for rep in range(5)
        for s in one(ST)
    ]
    rng = np.random.default_rng(20261227)
    J3 = []
    for i in range(40):
        ov = {k: float(H.CONFIG[k] * 2 ** rng.uniform(-1, 1)) for k in KEYS}
        for c in ('switch', 'both'):
            J3.append(dict(set='body', name=f'{c}_b{i:02d}', sel={}, mode='walking', rep=i % 5, contact=c, over=ov))
    J4 = []
    for f in (12.0, 22.0, 30.0):
        k = (2 * np.pi * f) ** 2 * 3.75
        J4 += [
            dict(
                set='arm',
                name=f'f{int(f)}_r{rep}',
                sel={},
                mode='walking',
                rep=rep,
                contact='switch',
                over=dict(k_arm=k, c_arm=2 * 0.35 * np.sqrt(k * 3.75)),
            )
            for rep in range(5)
        ]
    J4 += [
        dict(set='stiffwalk', name=f'{c}_r{rep}', sel={}, mode='walking', rep=rep, contact=c, over=K8)
        for c in ('switch', 'both')
        for rep in range(5)
    ]
    J5 = [
        dict(
            set='walk',
            name=f'left_r{rep}_{nm(s)}',
            sel=s,
            mode='walking',
            rep=rep,
            contact='left',
            noises=nz if not s else [None],
        )
        for rep in range(1)
        for s in one(W)
    ]
    ST2 = [s for s in ST if len(s) == 2 and not ({'sens_noise', 'bench_force_amps'} & set(s))]
    ix = np.random.default_rng(7).permutation(len(ST2))[:100]
    J6 = [
        dict(set='standcal', name=nm(ST2[i]), sel=ST2[i], mode='standing', rep=0, contact='switch', over=K8) for i in ix
    ]
    return dict(walk=J1, stand=J2, body=J3, small=J4, left=J5, standcal=J6)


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
