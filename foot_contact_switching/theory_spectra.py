"""Predict the hip and wrist spectra under alternating contact from the spectra simulated WITHOUT switching, using only the periodic contact factor (no fitted parameter)."""

import numpy as np, scoring as sc, solver as F, theory_body as ltp, spectra as P, json

H, X = F.H, F.X
X._init()
G = sc.G
N0 = 5.41e-7
NH = 8


def Tn(cfg, mode, seg, fgrid):
    """|T_n(f0)|^2 on an input grid: rows n=-NH..NH; seg 'hip' or 'wrist' averages the two sides, 'trunk' is one mass"""
    ix = {'hip': (0, 1), 'wrist': (3, 4), 'trunk': (2,)}[seg]
    Gm = ltp.gfac(cfg, mode) if mode != 'mean' else None
    if mode == 'mean':
        g = ltp.gfac(cfg, 'switch')
        Gm = np.zeros_like(g)
        Gm[:, 0] = g[:, 0]
    out = np.zeros((2 * NH + 1, len(fgrid)))
    for j, f in enumerate(fgrid):
        n, T = ltp.htf(cfg, f, 'switch', 16, Gm)
        k = 16
        out[:, j] = (np.abs(T[k - NH : k + NH + 1][:, ix]) ** 2).mean(1)
    return out


def run(sel, reps=range(5), verbose=True):
    cfg = H.apply_gait_stage(P.sel_cfg(sel))
    fs = 0.5 * cfg['pacing_freq']
    fg = np.linspace(0.3, 58.3, int(round(58 / sc.DG)) + 1)
    nm = 'base' if not sel else '+'.join(f'{k}={v}' for k, v in sel.items())
    res = {}
    for seg in ('hip', 'wrist'):
        Tm, Ts = Tn(cfg, 'mean', seg, fg)[NH], Tn(cfg, 'switch', seg, fg)
        S = {}
        for c in ('mean', 'switch', 'both'):
            v = np.mean(
                [np.load(f'out/walk__{c}_r{r}_{nm}.npz')[f'{seg}|flex|z|None|0.0'].astype(float) for r in reps], 0
            )
            ok = np.isfinite(v)
            S[c] = np.interp(G, G[ok], v[ok])
        Sc = np.maximum(S['mean'] - N0, 1e-9 * S['mean']) / np.interp(G, fg, Tm)
        pred = np.full(len(G), N0)
        carrier = N0 + np.interp(G, fg, Ts[NH]) * Sc
        for i, n in enumerate(range(-NH, NH + 1)):
            f_in = G - n * fs
            pred += np.where((f_in >= 0.3) & (f_in <= 50), np.interp(f_in, G, Sc) * np.interp(f_in, fg, Ts[i]), 0)
        res[seg] = dict(S=S, pred=pred, carrier=carrier, Tm=np.interp(G, fg, Tm), Ts=Ts, fg=fg)
        if verbose:
            for lo, hi in ((2.5, 20), (20, 45)):
                m = (G >= lo) & (G <= hi)
                e = 10 * np.log10(pred[m] / S['switch'][m])
                e0 = 10 * np.log10(S['mean'][m] / S['switch'][m])
                ec = 10 * np.log10(carrier[m] / S['switch'][m])
                print(
                    f'{nm:14s} {seg:5s} {lo}-{hi} Hz  prediction-simulation: bias {e.mean():+.2f} dB rms {np.sqrt((e**2).mean()):.2f} dB | without sidebands: bias {ec.mean():+.2f} rms {np.sqrt((ec**2).mean()):.2f} | constant contact vs switching: rms {np.sqrt((e0**2).mean()):.2f}'
                )
    return res, fs


if __name__ == '__main__':
    import pickle

    r, fs = run({})
    pickle.dump((r, fs), open('work/theory.pkl', 'wb'))
    for s in ({'walk_speed': 1}, {'walk_speed': 3}, {'deck_L': 1}, {'deck_W': 4}, {'deck_t': 1}, {'deck_zeta': 1}):
        run(s)
