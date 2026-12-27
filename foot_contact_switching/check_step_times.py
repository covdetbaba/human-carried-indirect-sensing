"""Accuracy of the step times estimated from each record, for five cases and a start error of 20 ms (Appendix C)."""

import numpy as np, solver as F, spectra as P, step_times as RF, json

H, X = F.H, F.X
X._init()
o = {'hip': [], 'wrist': []}
b0 = []
for sel in ({}, {'walk_speed': 1}, {'walk_speed': 3}, {'deck_L': 1}, {'deck_t': 3}):
    cfg = P.sel_cfg(sel, 'walking', dict(rep_seed=0))
    S = list(cfg['sensors'])
    ens = F.run_ensemble(cfg, S)
    for i, p in enumerate(ens['passes']):
        fs = p['fs']
        n0 = len(p['tau'])
        i0 = H._trim_index(p, n0)
        s, t, T0 = RF.true_steps(p, p['fp'], int(cfg.get('gait_seed', 0)) + i, float(cfg['gait_step_cv']))
        e = np.random.default_rng(17000 + i).normal(0, 0.02, s.size)
        e[0] = 0
        s2 = np.maximum.accumulate(s + e + np.arange(s.size) * 1e-9)
        for sn in ('hipL', 'wristL'):
            y = np.array([P.raw(p, sn, ax, a, i, n0, fs, cfg, None) for a, ax in enumerate(P.AX)])[:, i0:]
            s3, J = RF.refine(y, t[i0:], s2, T0)
            k = (s[J] > t[i0] + 0.0) & (s[J] < t[-1] - 0.0)
            jj = J[k]
            er = 1000 * (s3 - s)[jj]
            r = er.copy()
            for q in (0, 1):
                r[jj % 2 == q] -= np.median(r[jj % 2 == q])
            o[sn[:-1]].append(np.sqrt((r**2).mean()))
            b0.append(1000 * (s2 - s)[jj].std())
for k, v in o.items():
    v = np.array(v)
    print(
        k,
        'rms step-time error per record (ms), left-right offset removed: median %.2f, 90%% %.2f, max %.2f, n=%d'
        % (np.median(v), np.percentile(v, 90), v.max(), len(v)),
    )
print('start error', np.median(b0))
