"""Practical processing: step times estimated from each record alone (start error 20 ms), without and with 5% step-to-step amplitude variation. Realization 0, all decks, alternating and average contact."""

import run_walk_stand as Q, run_controls as run2, spectra as P, solver as F, step_times as RF, json, os, time, numpy as np
from multiprocessing import Pool

H, X = F.H, F.X


def job(a):
    if 'hv' not in X._W:
        X._init()
    fn = f"out2/tref__{a['name']}.npz"
    if os.path.exists(fn):
        return a['name'], 'skip'
    F.CONTACT = {'switch': None}.get(a['contact'], a['contact'])
    cfg = P.sel_cfg(a['sel'], 'walking', dict(rep_seed=a['rep']))
    S = list(cfg['sensors'])
    ens = F.run_ensemble(cfg, S)
    F.CONTACT = None
    rig = F.run_ensemble(H.rigid_twin_cfg(cfg), S)
    res = {}
    st = []
    for nm, kw in (
        ('raw20', dict(sigma=0.02, ref=False)),
        ('ref20', dict(sigma=0.02, ref=True, stat=st)),
        ('ref20amp5', dict(sigma=0.02, ref=True, asig=0.05)),
    ):
        o = RF.spectra_ref(cfg, ens, rig, **kw)
        for k, v in o.items():
            res['|'.join((nm,) + k)] = v.astype(np.float32)
    np.savez(fn + '.tmp.npz', meta=json.dumps(a), stat=json.dumps(st), **res)
    os.replace(fn + '.tmp.npz', fn)
    return a['name'], 'ok'


if __name__ == '__main__':
    os.makedirs('out2', exist_ok=True)
    A = run2.jobs()
    L = [j for j in Q.jobs()['walk'] if j['rep'] == 0 and j['contact'] == 'switch']
    J = []
    for j in L:
        J += [j, dict(j, name=j['name'].replace('switch_', 'mean_'), contact='mean')]
    t = time.time()
    with Pool(2) as p:
        for i, r in enumerate(p.imap_unordered(job, J)):
            print(i, *r, '%.0f' % (time.time() - t), flush=True) if i % 10 == 0 else None
    print('DONE %.0f' % (time.time() - t))
