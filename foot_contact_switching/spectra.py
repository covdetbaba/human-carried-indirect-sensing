"""Fast spectra: same steps as human_di.ens_device_spectra (line detection, union with the rigid twin, joint least squares, Hann CSD, average, SV1),
plus one spectrum per axis. Least squares solved through the normal equations of the shared harmonic basis; falls back to lstsq if ill-conditioned.
"""

import numpy as np, solver as F
from scipy.linalg import cho_factor, cho_solve, LinAlgError

H, X = F.H, F.X
AX = H.AXIS_NAMES
SENS = ['hipL', 'hipR', 'wristL', 'wristR']
NF = H.OBS_NFFT


def sel_cfg(sel, mode='walking', over=None):
    cfg = X.base_cfg(mode)
    for p in X.PARAMS_ALL:
        if p == 'walk_speed' and mode == 'standing':
            continue
        cfg[p] = X.LEVELS[p][sel.get(p, X.BASE[p])]
        X._W['db'].apply_depends(cfg, p)
    if over:
        cfg.update(over)
    return cfg


def detect(sig, fs, cfg, lines):
    """human_di.detect_comb_lines with index ranges in place of boolean masks (Hann branch); other branches call the original"""
    n = len(sig)
    nps = int(min(8192, n))
    sp = min((abs(b - a) for a, b in zip(lines, lines[1:])), default=0.0)
    if (len(lines) > 1 and sp > 0 and nps >= 64 and 4.0 * fs / nps > sp) or nps < 64:
        return H.detect_comb_lines(sig, fs, cfg, lines)
    f, Pp = H.sps.welch(
        H.sps.detrend(np.asarray(sig, float), type='linear'), fs=fs, nperseg=nps, noverlap=nps // 2, detrend=False
    )
    df = f[1] - f[0]
    thr = 10.0 ** (float(cfg.get('comb_snr_db', 6.0)) / 10.0)
    half = max(1.5 * df, 0.15)
    off = np.ones(len(f), bool)
    top = max(lines) + 1.0
    m = int(np.searchsorted(f, top + 1.0, 'right'))
    ff = f[:m]
    c_ = np.asarray(lines)
    j = np.clip(np.searchsorted(c_, ff), 1, len(c_) - 1)
    near = np.minimum(np.abs(ff - c_[j - 1]), np.abs(ff - c_[j]))
    o = (near > half) & (ff <= top)
    oi = np.nonzero(o)[0]
    fo = ff[oi]
    Po = Pp[oi]
    band = max(8.0 * df, 3.0 * sp, 1.5)
    keep = []
    for c in lines:
        a, b = np.searchsorted(ff, c - half - 1e-12), np.searchsorted(ff, c + half + 1e-12, 'right')
        L = [k for k in range(max(a - 1, 0), min(b + 1, m)) if abs(ff[k] - c) <= half]
        if not L:
            continue
        a2, b2 = np.searchsorted(fo, c - band - 1e-9), np.searchsorted(fo, c + band + 1e-9, 'right')
        while a2 < b2 and abs(fo[a2] - c) > band:
            a2 += 1
        while b2 > a2 and abs(fo[b2 - 1] - c) > band:
            b2 -= 1
        v = Po[a2:b2]
        if len(v) < 4:
            v = Po
        if len(v) < 4:
            keep.append(c)
            continue
        h = len(v) // 2
        if len(v) % 2:
            md = np.partition(v, h)[h]
        else:
            q = np.partition(v, (h - 1, h))
            md = 0.5 * (q[h - 1] + q[h])
        if float(Pp[L].max()) >= thr * float(md):
            keep.append(c)
    return keep


def est_tau(p, sigma, seed, fp, gseed, cv):
    """gait clock rebuilt from step times that carry errors of standard deviation sigma (s)"""
    t = np.arange(1, len(p['tau']) + 1) / p['fs']
    T0 = 1 / fp
    n = int(np.ceil(float(t[-1]) * fp * 1.6)) + 8
    r = np.random.default_rng(900001 + 7919 * gseed)
    d = T0 * np.clip(1 + cv * r.standard_normal(n), 0.5, 1.5)
    s = np.concatenate(([0.0], np.cumsum(d)))
    assert np.allclose(np.interp(t, s, np.arange(s.size) * T0), p['tau'], atol=1e-9)
    e = np.random.default_rng(seed).normal(0, sigma, s.size)
    e[0] = 0
    s2 = np.maximum.accumulate(s + e + np.arange(s.size) * 1e-9)
    return np.interp(t, s2, np.arange(s.size) * T0)


def raw(p, s, ax, a, i, n0, fs, cfg, noise):
    """device signal with its own white noise; 'hipM' is the mean of the two (synchronised) hip signals"""
    if s == 'hipM':
        return 0.5 * (raw(p, 'hipL', ax, a, i, n0, fs, cfg, noise) + raw(p, 'hipR', ax, a, i, n0, fs, cfg, noise))
    nz = float(noise) if noise is not None else H.sensor_noise_of(cfg, s)
    return p['clean3'][s][ax] + H._white_noise(
        n0,
        fs,
        nz,
        5000
        + 17 * i
        + 101 * H.SENSOR_SEED[s]
        + 1000003 * int(cfg.get('noise_draw', 0))
        + H.REP_NOISE * int(cfg.get('rep_seed', 0) or 0)
        + H.AXIS_SEED[a],
    )


def spectra(cfg, ens, rig, noise=None, tau_sigma=0.0, tau_seed=0, rcache=None, extra=()):
    # rcache: dict kept by the caller for one rigid twin, noise level and gait clock, so that its line detection is done once
    stand = bool(ens.get('standing'))
    acc = {}
    f = None
    for i, (p, q) in enumerate(zip(ens['passes'], rig['passes'])):
        fs = p['fs']
        n0 = len(p['clean3']['hipL']['X'])
        i0 = H._trim_index(p, n0)
        n = n0 - i0
        basis = None
        if not stand:
            tau = p['tau']
            assert np.allclose(tau, q['tau'], atol=1e-12)
            if tau_sigma > 0:
                rep = int(cfg.get('rep_seed', 0) or 0)
                tau = est_tau(
                    p,
                    tau_sigma,
                    tau_seed * 1000 + i + 7 * rep,
                    p['fp'],
                    int(cfg.get('gait_seed', 0)) + i + H.REP_GAIT * rep,
                    float(cfg.get('gait_step_cv', 0.0)),
                )
            tr = tau[i0:] - tau[i0]
            lines = [c for c in H.comb_line_freqs(cfg, p['fp']) if c <= 0.49 * fs]
            f0 = 0.5 * p['fp']
            K = len(lines)
            z = np.exp(2j * np.pi * f0 * tr)
            Z = np.empty((K, n), complex)
            Z[0] = z
            for k in range(1, K):
                Z[k] = Z[k - 1] * z
            Bm = np.empty((2 * K, n))
            Bm[0::2] = Z.imag
            Bm[1::2] = Z.real
            Gm = Bm @ Bm.T
            tu = np.linspace(0.0, tr[-1], n)
            fst = (n - 1) / tr[-1]
        for s in SENS + list(extra):
            fl = np.empty((3, n))
            ri = np.empty((3, n))
            for a, ax in enumerate(AX):
                y = raw(p, s, ax, a, i, n0, fs, cfg, noise)[i0:]
                b = raw(q, s, ax, a, i, n0, fs, cfg, noise)[i0:]
                if not stand:
                    da = detect(np.interp(tu, tr, y), fst, cfg, list(lines))
                    db = None if rcache is None else rcache.get((i, s, a))
                    if db is None:
                        db = detect(np.interp(tu, tr, b), fst, cfg, list(lines))
                        if rcache is not None:
                            rcache[i, s, a] = db
                    ks = sorted({int(round(c / f0)) for c in da} | {int(round(c / f0)) for c in db})
                    if ks:
                        lo = [k for k in ks if k * f0 <= 8.0]
                        hi = [k for k in ks if k * f0 > 8.0]
                        lim = max(4, int(0.15 * n))
                        while 2 * (len(lo) + len(hi)) > lim and hi:
                            hi.pop()
                        while 2 * len(lo) > lim and len(lo) > 1:
                            lo.pop()
                        idx = np.array([j for k in lo + hi for j in (2 * k - 2, 2 * k - 1)])
                        Xs = Bm[idx]
                        Y = np.column_stack((y, b))
                        Gs = Gm[np.ix_(idx, idx)]
                        try:
                            ev = np.linalg.cond(Gs) if len(idx) < 60 else None
                            c_ = cho_factor(Gs)
                            co = cho_solve(c_, Xs @ Y)
                            r_ = Y - Xs.T @ co
                            co2 = cho_solve(c_, Xs @ r_)
                            Y = r_ - Xs.T @ co2  # one refinement step
                            if not np.all(np.isfinite(Y)) or (ev is not None and ev > 1e10):
                                raise LinAlgError
                        except LinAlgError:
                            Y = np.column_stack([v - Xs.T @ np.linalg.lstsq(Xs.T, v, rcond=None)[0] for v in (y, b)])
                        y, b = Y[:, 0], Y[:, 1]
                fl[a], ri[a] = y, b
            for tag, ch in (('flex', fl), ('rigid', ri)):
                f, G, _ = H.record_csd(ch, fs, cfg, nfft=NF)
                acc[tag, s] = G if (tag, s) not in acc else acc[tag, s] + G
    N = len(ens['passes'])
    g = np.linspace(cfg['psd_fmin'], cfg['psd_fmax'], 750)
    grid = ens['grid']
    df = grid[1] - grid[0]
    out = {}
    for part in ('wrist', 'hip') + tuple(extra):
        for tag in ('flex', 'rigid'):
            Gs = [acc[tag, part + sd] / N for sd in 'LR'] if part in ('wrist', 'hip') else [acc[tag, part] / N]
            cur = dict(sv1=sum(H.sv1_of(G) for G in Gs) / len(Gs))
            for a, ax in enumerate('xyz'):
                cur[ax] = sum(np.real(G[:, a, a]) for G in Gs) / len(Gs)
            for k, v in cur.items():
                out[part, tag, k] = np.interp(
                    g, grid, H.smooth_psd(np.interp(grid, f, v), df, cfg['psd_smooth_hz']), left=np.nan, right=np.nan
                )
    return out


def quant(y):
    c, pk = X._enc(y)
    return H.display_decode(c, pk, len(y))


G750 = np.linspace(0.3, 50.0, 750)


def score(out, refs, bands, Tres, part, curve='sv1', q=True):
    S, B = out[part, 'flex', curve], out[part, 'rigid', curve]
    if q:
        S, B = quant(S), quant(B)
    return H.obs_curve_device(G750, S, B, [tuple(r) for r in refs], bands, Tres)[0]
