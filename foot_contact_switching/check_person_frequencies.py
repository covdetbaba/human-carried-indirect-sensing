"""Shift of the deck frequencies caused by a standing or walking person, for all decks."""

import numpy as np, pandas as pd, scipy.linalg as sl, solver as F, spectra as P
from scipy.optimize import linear_sum_assignment

H, X = F.H, F.X
X._init()
K = pd.read_pickle('work/known.pkl')
K = K[K.set == 'walk']
STAND = dict(k_leg=160e3, c_leg=3959.7979746446663)


def deck_modes(S):
    """Undamped modes, with the massless rotations condensed; modal damping from the damping matrix."""
    m = np.diag(S.M).copy()
    t = m > 0
    k = 0.5 * (S.K + S.K.T)
    T = np.zeros((len(m), t.sum()))
    T[t] = np.eye(t.sum())
    if (~t).any():
        T[~t] = -np.linalg.solve(k[np.ix_(~t, ~t)], k[np.ix_(~t, t)])
    lam, U = sl.eigh(T.T @ k @ T, np.diag(m[t]))
    Q = T @ U
    om = np.sqrt(np.abs(lam))
    keep = om < 2 * np.pi * 150
    return om[keep], Q[:, keep], np.diag(Q.T @ S.C @ Q)[keep]


def coupled(om, Q, cd, hum, rows, eta):
    q = len(om)
    d = np.r_[np.ones(q), np.diag(hum['M'])]
    k, c = sl.block_diag(np.diag(om**2), hum['K_free']), sl.block_diag(np.diag(cd), hum['C_free'])
    for (j, a), N in rows.items():
        g = np.zeros(q + 15)
        g[:q] = -(N @ Q)
        g[q + 3 * j + a] = 1
        k += eta * hum['kleg'][j, a] * np.outer(g, g)
        c += eta * hum['cleg'][j, a] * np.outer(g, g)
    n = len(d)
    w, V = np.linalg.eig(np.block([[np.zeros((n, n)), np.eye(n)], [-k / d[:, None], -c / d[:, None]]]))
    i = w.imag > 1e-6
    W = np.abs(V[:n, i] * np.sqrt(d)[:, None]) ** 2
    return np.abs(w[i]) / 2 / np.pi, W / W.sum(0)


out = []
decks = [{}] + [{p: i} for p in X.PARAMS_ALL if p.startswith(('deck_', 'sec_')) for i in range(len(X.LEVELS[p])) if i != X.BASE[p]]
for sel in decks:
    labels = K[K.sel.astype(str) == str(sel).replace("'", '"')].label.unique()
    assert len(labels), sel
    for mode in ('standing', 'walking'):
        cfg = P.sel_cfg(sel, mode, STAND if mode == 'standing' else None)
        B = H.build_deck(cfg)
        S = H.DeckSolver(B, 1e-3)
        om, Q, cd = deck_modes(S)
        fd = om / 2 / np.pi
        hum = H.build_human(cfg)
        L = cfg['deck_L']
        half = 0.5 * float(cfg['stance_width' if mode == 'standing' else 'step_width'])
        y = (float(B['yw']) + half, float(B['yw']) - half)
        eta, xs, res = 1.0, [0.5], 1 / 30
        if mode == 'walking':
            tau = np.arange(8192) / 8192 * 2 / cfg['pacing_freq']
            eta = float(np.mean(H.stance_weight('L', tau, cfg, 'contact')))
            xs, res = np.linspace(0.05, 0.95, 19), 1 / (L / cfg['walk_speed'] - 1.5)
        f0 = dict(zip(B['labels'], B['freqs']))
        for x in xs:
            rows = {(j, a): S.load_vector(x * L, y[j], np.eye(3)[a]) for j in (0, 1) for a in range(3)}
            f, W = coupled(om, Q, cd, hum, rows, eta)
            pair = dict(zip(*linear_sum_assignment(-W[: len(om)])))
            for lab in labels:
                i = int(np.argmin(np.abs(fd - f0[lab])))
                d = f[pair[i]] - fd[i]
                out.append((str(sel), mode, lab, abs(d), 100 * abs(d) / fd[i], abs(d) / res))
D = pd.DataFrame(out, columns=['sel', 'mode', 'label', 'hz', 'pct', 'ratio'])
for mode, g in D.groupby('mode'):
    b = g[g.sel == '{}']
    print(
        '%s, %d decks, %d modes: largest shift %.4f Hz, %.2f%%, %.2f times the frequency resolution; baseline deck %.4f Hz'
        % (mode, g.sel.nunique(), len(g.drop_duplicates(['sel', 'label'])), g.hz.max(), g.pct.max(), g.ratio.max(), b.hz.max())
    )
