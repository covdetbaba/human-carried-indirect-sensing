"""Model against published measurements on walking subjects (Chadefaux et al. 2021): vibration transmissibility at the lower back and apparent mass."""

import numpy as np, solver as F, theory_body as ltp

H, X = F.H, F.X


def am(cfg, f0, mode='switch', N=16):
    """normalised apparent mass at the input frequency: force from the feet / (M * base acceleration)"""
    M, K, C, kl, cl = ltp.body(cfg)
    n, T = ltp.htf(cfg, f0, mode, N)
    return abs((M * T[N]).sum() / M.sum())


base = H.apply_gait_stage(dict(H.CONFIG))
for nm, fp, ff, pub in (
    (
        'in place (1.4 Hz cadence)',
        1.4,
        (5, 10, 15, 20, 25, 30),
        dict(
            L5=(1.19, 0.55, 0.26, 0.12, 0.09, 0.07),
            sd=(0.36, 0.11, 0.11, 0.05, 0.04, 0.05),
            AM=(0.92, 0.29, 0.21, 0.13, 0.08, 0.07),
        ),
    ),
    ('treadmill (1.8 Hz cadence)', 1.8, (2, 4, 6, 8, 10, 12), dict(AM=(1.33, 0.90, 0.39, 0.25, 0.19, 0.15))),
):
    for leg, ov in (('walking leg 20 kN/m', {}), ('stiff leg 160 kN/m', dict(k_leg=1.6e5, c_leg=1400 * 8**0.5))):
        cfg = dict(base, pacing_freq=fp, **ov)
        print(nm, leg)
        for i, f in enumerate(ff):
            n, T = ltp.htf(cfg, f, 'switch')
            N = 16
            print(
                '  %4.1f Hz  model hip %.2f trunk %.2f wrist %.2f'
                % (f, np.sqrt(0.5 * (abs(T[N, 0]) ** 2 + abs(T[N, 1]) ** 2)), abs(T[N, 2]), abs(T[N, 3])),
                '| measured L5 %.2f (%.2f)' % (pub['L5'][i], pub['sd'][i]) if 'L5' in pub else '',
                '| apparent mass model %.2f measured %.2f' % (am(cfg, f), pub['AM'][i]),
            )
