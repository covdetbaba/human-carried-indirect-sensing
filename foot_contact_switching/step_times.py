"""Step times estimated from one device record alone: Gauss-Newton on the gait clock (piecewise linear between steps) with the harmonic amplitudes projected out."""

import numpy as np, spectra as P, solver as F
from scipy.signal import firwin, filtfilt

H, X = F.H, F.X


def true_steps(p, fp, gseed, cv):
    t = np.arange(1, len(p['tau']) + 1) / p['fs']
    T0 = 1 / fp
    n = int(np.ceil(float(t[-1]) * fp * 1.6)) + 8
    r = np.random.default_rng(900001 + 7919 * gseed)
    s = np.concatenate(([0.0], np.cumsum(T0 * np.clip(1 + cv * r.standard_normal(n), 0.5, 1.5))))
    assert np.allclose(np.interp(t, s, np.arange(s.size) * T0), p['tau'], atol=1e-9)
    return s, t, T0


def refine(y, t, s0, T0, stages=((4.0, 6), (8.0, 5), (16.0, 5), (30.0, 5), (45.0, 5)), dec=5, prior=0.04):
    """y: 3 x n record on times t; s0: rough step times. Returns refined step times (only steps touching the record move)."""
    b = firwin(61, 90.0, fs=1000.0)
    z = filtfilt(b, [1.0], y - y.mean(1, keepdims=True), axis=1)[:, ::dec]
    u = t[::dec]
    s = s0.copy()
    N = np.arange(s.size)
    j0, j1 = np.searchsorted(s, u[0]) - 1, np.searchsorted(s, u[-1]) + 1
    J = np.arange(max(j0, 0), min(j1 + 1, s.size))
    f0 = 0.5 / T0
    for fmax, it in stages:
        K = int(fmax / f0)
        for _ in range(it):
            i = np.clip(np.searchsorted(s, u, 'right') - 1, 0, s.size - 2)
            d = s[i + 1] - s[i]
            x = (u - s[i]) / d
            tau = T0 * (i + x)
            w = np.exp(2j * np.pi * f0 * tau)
            Z = np.cumprod(np.repeat(w[None], K, 0), 0)
            k = np.arange(1, K + 1)[:, None]
            Phi = np.vstack((np.ones(u.size), Z.real, Z.imag)).T
            Q, Rr = np.linalg.qr(Phi)
            A = np.zeros((J.size, J.size))
            g = np.zeros(J.size)
            co = np.linalg.solve(Rr, Q.T @ z.T)
            dP = np.vstack((np.zeros(u.size), -2 * np.pi * f0 * k * Z.imag, 2 * np.pi * f0 * k * Z.real)).T
            dy = dP @ co
            r = z.T - Phi @ co
            v = (r**2).mean()
            D = np.zeros((u.size, J.size))
            a = i - J[0]
            D[np.arange(u.size), np.clip(a, 0, J.size - 1)] = -T0 * (1 - x) / d
            m = a + 1 < J.size
            D[np.nonzero(m)[0], a[m] + 1] = -T0 * x[m] / d[m]
            for c in range(3):
                Ja = D * dy[:, c : c + 1]
                Ja = Ja - Q @ (Q.T @ Ja)
                A += Ja.T @ Ja
                g += Ja.T @ r[:, c]
            A += np.eye(J.size) * v / prior**2
            g -= (s[J] - s0[J]) * v / prior**2
            ds = np.linalg.solve(A, g)
            ds = np.clip(ds, -0.02, 0.02)
            s[J] += ds
            s = np.maximum.accumulate(s + N * 1e-9)
            if np.abs(ds).max() < 1e-5:
                break
    return s, J


def amp(p, s, sig, seed):
    """step-to-step amplitude factor, linear between mid-steps"""
    t = np.arange(1, len(p['tau']) + 1) / p['fs']
    e = np.random.default_rng(seed).normal(0, sig, s.size)
    return np.interp(t, 0.5 * (s[1:] + s[:-1]), e[1:])


def spectra_ref(cfg, ens, rig, sigma=0.0, seed=17, ref=True, asig=0.0, extra=(), stat=None):
    """as pipe.spectra, but each record of each device is timed on its own"""
    acc = {}
    f = None
    rep = int(cfg.get('rep_seed', 0) or 0)
    for i, (p, q) in enumerate(zip(ens['passes'], rig['passes'])):
        fs = p['fs']
        n0 = len(p['clean3']['hipL']['X'])
        i0 = H._trim_index(p, n0)
        n = n0 - i0
        fp = p['fp']
        s, t, T0 = true_steps(
            p, fp, int(cfg.get('gait_seed', 0)) + i + H.REP_GAIT * rep, float(cfg.get('gait_step_cv', 0.0))
        )
        e = np.random.default_rng(seed * 1000 + i + 7 * rep).normal(0, sigma, s.size) if sigma else np.zeros(s.size)
        e[0] = 0
        s2 = np.maximum.accumulate(s + e + np.arange(s.size) * 1e-9)
        lines = [c for c in H.comb_line_freqs(cfg, fp) if c <= 0.49 * fs]
        f0 = 0.5 * fp
        K = len(lines)
        am = amp(p, s, asig, seed * 77 + i + 7 * rep) if asig else None
        for sn in P.SENS + list(extra):
            Y = np.array([P.raw(p, sn, ax, a, i, n0, fs, cfg, None) for a, ax in enumerate(P.AX)])
            B = np.array([P.raw(q, sn, ax, a, i, n0, fs, cfg, None) for a, ax in enumerate(P.AX)])
            if asig:
                gait = (
                    np.array(
                        [
                            (
                                0.5 * (q['clean3']['hipL'][ax] + q['clean3']['hipR'][ax])
                                if sn == 'hipM'
                                else q['clean3'][sn][ax]
                            )
                            for ax in P.AX
                        ]
                    )
                    * am
                )
                Y = Y + gait
                B = B + gait
            Y, B = Y[:, i0:], B[:, i0:]
            tt = t[i0:]
            sets = []
            bas = []
            for y in (Y, B):
                sr = s2
                if ref:
                    sr, J = refine(y, tt, s2, T0)
                    if stat is not None:
                        k = (s[J] > tt[0]) & (s[J] < tt[-1])
                        er = (sr - s)[J][k]
                        e0 = (s2 - s)[J][k]
                        stat.append((sn, 1000 * (er - er.mean()).std(), 1000 * (e0 - e0.mean()).std()))
                tr = np.interp(tt, sr, np.arange(s.size) * T0)
                tr = tr - tr[0]
                tu = np.linspace(0, tr[-1], n)
                fst = (n - 1) / tr[-1]
                sets.append([P.detect(np.interp(tu, tr, v), fst, cfg, list(lines)) for v in y])
                z = np.exp(2j * np.pi * f0 * tr)
                Z = np.empty((K, n), complex)
                Z[0] = z
                for k in range(1, K):
                    Z[k] = Z[k - 1] * z
                Bm = np.empty((2 * K, n))
                Bm[0::2] = Z.imag
                Bm[1::2] = Z.real
                bas.append(Bm)
            for tag, y, Bm in (('flex', Y, bas[0]), ('rigid', B, bas[1])):
                o = np.empty((3, n))
                for a in range(3):
                    ks = sorted({int(round(c / f0)) for c in sets[0][a]} | {int(round(c / f0)) for c in sets[1][a]})
                    v = y[a]
                    if ks:
                        lo = [k for k in ks if k * f0 <= 8.0]
                        hi = [k for k in ks if k * f0 > 8.0]
                        lim = max(4, int(0.15 * n))
                        while 2 * (len(lo) + len(hi)) > lim and hi:
                            hi.pop()
                        while 2 * len(lo) > lim and len(lo) > 1:
                            lo.pop()
                        Xs = Bm[np.array([j for k in lo + hi for j in (2 * k - 2, 2 * k - 1)])]
                        G = Xs @ Xs.T
                        for _ in range(2):
                            v = v - Xs.T @ np.linalg.solve(G, Xs @ v)
                    o[a] = v
                f, Gc, _ = H.record_csd(o, fs, cfg, nfft=P.NF)
                acc[tag, sn] = Gc if (tag, sn) not in acc else acc[tag, sn] + Gc
    N = len(ens['passes'])
    g = np.linspace(cfg['psd_fmin'], cfg['psd_fmax'], 750)
    grid = ens['grid']
    df = grid[1] - grid[0]
    out = {}
    for part in ('wrist', 'hip') + tuple(extra):
        for tag in ('flex', 'rigid'):
            Gs = [acc[tag, part + sd] / N for sd in 'LR'] if part in ('wrist', 'hip') else [acc[tag, part] / N]
            v = sum(H.sv1_of(Gx) for Gx in Gs) / len(Gs)
            out[part, tag, 'sv1'] = np.interp(
                g, grid, H.smooth_psd(np.interp(grid, f, v), df, cfg['psd_smooth_hz']), left=np.nan, right=np.nan
            )
    return out


if __name__ == '__main__':
    import time, scoring as sc, json

    X._init()
    cfg = P.sel_cfg({}, 'walking', dict(rep_seed=0))
    S = list(cfg['sensors']) + ['torso']
    ens = F.run_ensemble(cfg, S)
    rig = F.run_ensemble(H.rigid_twin_cfg(cfg), S)
    R_, b, T, row = sc.refs('walking', {})
    h = max(1 / T, sc.DG)

    def sco(o):
        return {
            part: {
                l: round(
                    sc.mode(
                        sc.smooth(sc.quant(o[part, 'flex', 'sv1'])),
                        sc.smooth(sc.quant(o[part, 'rigid', 'sv1'])),
                        fr,
                        a,
                        c,
                        h,
                    )['oi'],
                    1,
                )
                for (l, fr), (a, c) in zip(R_, b)
            }
            for part in ('wrist', 'hip')
        }

    print('exact (pipe)', sco(P.spectra(cfg, ens, rig)))
    print('exact (this code, no refinement)', sco(spectra_ref(cfg, ens, rig, 0.0, ref=False)))
    for sg in (0.02, 0.04):
        t = time.time()
        st = []
        o = spectra_ref(cfg, ens, rig, sg, ref=True, stat=st)
        z = {k: np.array([v[1] for v in st if v[0][:-1] == k]) for k in ('wrist', 'hip')}
        print(
            'start error %.0f ms -> refined' % (1000 * sg),
            sco(o),
            '| step-time error after refinement (ms) median/90%%/max: wrist %.2f/%.2f/%.2f hip %.2f/%.2f/%.2f'
            % tuple(x for k in z for x in (np.median(z[k]), np.percentile(z[k], 90), z[k].max())),
            'before %.1f' % np.median([v[2] for v in st]),
            '%.0f s' % (time.time() - t),
        )
