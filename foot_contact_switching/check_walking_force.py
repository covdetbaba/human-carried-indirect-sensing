"""Origin of the maxima near 4 and 6 Hz with average contact at a shaker force of 30 N: the simulation is repeated without the shakers and without the walking force."""

import numpy as np, solver as F, spectra as P

H, X = F.H, F.X
G = P.G750
prepare = F._prep
NO_FORCE = [False]


def prep(cfg, cache):
    r = prepare(cfg, cache)
    if NO_FORCE[0]:  # the total force of the feet on the deck, including the body weight, is zero
        r['F3'] = np.zeros_like(r['F3'])
        r['F3'][2] = -cfg['body_mass'] * H.G_ACC
    return r


F._prep = prep


def simulate(rep, shakers=True, walking_force=True):
    cfg = P.sel_cfg({'bench_force_amps': 1}, 'walking', dict(rep_seed=rep))
    if not shakers:
        cfg['bench_force_amps'] = tuple(1e-6 * np.asarray(cfg['bench_force_amps'], float).ravel())
    S = list(cfg['sensors'])
    F.CONTACT, NO_FORCE[0] = 'mean', not walking_force
    ens = F.run_ensemble(cfg, S)
    F.CONTACT, NO_FORCE[0] = None, False
    return P.spectra(cfg, ens, F.run_ensemble(H.rigid_twin_cfg(cfg), S))


if __name__ == '__main__':
    X._init()
    db = lambda v: 10 * np.log10(v)
    for name, kw in (
        ('shakers and walking force', {}),
        ('without the shakers', dict(shakers=False)),
        ('without the walking force', dict(walking_force=False)),
    ):
        o = [simulate(r, **kw) for r in range(5)]
        for part in ('wrist', 'hip'):
            y = db(np.mean([x[part, 'flex', 'sv1'] for x in o], 0))
            t = []
            for a, b in ((3.4, 4.4), (5.4, 6.4)):
                m = (G >= a) & (G <= b)
                t.append(f'{y[m].max():.1f} dB at {G[m][y[m].argmax()]:.2f} Hz')
            print(f'{name:26s} {part:5s}', ' | '.join(t))
