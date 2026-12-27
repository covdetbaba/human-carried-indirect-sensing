"""Harmonic-balance (linear time-periodic) solution of the vertical body model with alternating foot contact.
Deck acceleration at f0 -> segment acceleration at f0 + n*f_stride. Regular gait (no step-time variability)."""

import numpy as np, solver as F

H, X = F.H, F.X


def body(cfg):
    h = H.build_human(cfg)
    z = [2, 5, 8, 11, 14]
    ix = np.ix_(z, z)
    return np.diag(h['M'])[z], h['K_free'][ix], h['C_free'][ix], h['kleg'][:, 2], h['cleg'][:, 2]


def gfac(cfg, mode='switch', n=4096):
    fp = cfg['pacing_freq']
    t = np.arange(n) / n * (2 / fp)
    if mode == 'both':
        g = np.ones((2, n))
    elif mode == 'left':
        g = np.vstack((np.ones(n), np.zeros(n)))
    else:
        g = np.array([H.stance_weight(s, t, cfg, 'contact') for s in 'LR'])
    return np.fft.fft(g, axis=1) / n


def htf(cfg, f0, mode='switch', N=16, Gm=None):
    """returns n, T[n,seg]: acceleration ratio at f0+n*fs (seg: hipL,hipR,trunk,wristL,wristR)"""
    M, K, C, kl, cl = body(cfg)
    fs = 0.5 * cfg['pacing_freq']
    Gm = gfac(cfg, mode) if Gm is None else Gm
    ns = np.arange(-N, N + 1)
    m = len(ns)
    w = 2 * np.pi * (f0 + ns * fs)
    A = np.zeros((5 * m, 5 * m), complex)
    b = np.zeros(5 * m, complex)
    for a in range(m):
        A[5 * a : 5 * a + 5, 5 * a : 5 * a + 5] += np.diag(-w[a] ** 2 * M) + 1j * w[a] * C + K
        for c in range(m):
            for s in (0, 1):
                g = Gm[s][(ns[a] - ns[c]) % Gm.shape[1]] * (kl[s] + 1j * w[c] * cl[s])
                A[5 * a + s, 5 * c + s] += g
                if ns[c] == 0:
                    b[5 * a + s] += g
    q = np.linalg.solve(A, b).reshape(m, 5)
    return ns, q * (w[:, None] / w[N]) ** 2


if __name__ == '__main__':
    cfg = H.apply_gait_stage(dict(X.CONFIG if hasattr(X, 'CONFIG') else H.CONFIG))
    print('fp', cfg['pacing_freq'], 'duty', cfg['duty_factor'])
    dB = lambda x: 10 * np.log10(x)
    for f0 in (1.80, 7.21, 12.29, 16.15, 24.87, 37.2):
        for md in ('switch', 'both', 'left'):
            n, T = htf(cfg, f0, md)
            P = np.abs(T) ** 2
            h = 0.5 * (P[:, 0] + P[:, 1])
            w = 0.5 * (P[:, 3] + P[:, 4])
            N = 16
            print(
                '%5.2f Hz %-6s hip carrier %.3f sidebands/carrier %.3f | wrist carrier %.3f sidebands/carrier %.3f'
                % (f0, md, h[N] ** 0.5, (h.sum() - h[N]) / h[N], w[N] ** 0.5, (w.sum() - w[N]) / w[N]),
                '| hip +-1,2,3 (dB)',
                np.round(dB(h[[N - 3, N - 2, N - 1, N + 1, N + 2, N + 3]] / h[N] + 1e-12), 1) if md == 'switch' else '',
                '| wrist',
                np.round(dB(w[[N - 3, N - 2, N - 1, N + 1, N + 2, N + 3]] / w[N] + 1e-12), 1) if md == 'switch' else '',
            )
