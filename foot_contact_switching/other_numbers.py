"""Single numbers quoted in the text: vibration level under the feet, bias of the spectra, copies of T1, standing resonance."""

import json

import numpy as np
import pandas as pd
import scoring as sc
import solver as F
import spectra as P
import theory_body as ltp
import theory_spectra as T

H = F.H
G = sc.G
fg = np.linspace(0.3, 50, 750)

print('1. vertical deck acceleration under the feet (rms) and mean wrist index between 2.5 and 20 Hz')
K = pd.read_pickle('work/known.pkl')
K = K[(K.set == 'walk') & (K.contact.astype(str) == 'switch') & (K.tau == 0) & (K.part == 'wrist') & K.fam.isin(['B', 'T'])]
K = K[(K.f >= 2.5) & (K.f < 20) & (K.noise.astype(str) == 'None')]
cfg = H.apply_gait_stage(P.sel_cfg({}))
Tm = T.Tn(cfg, 'mean', 'hip', fg)[T.NH]
levels = F.X.LEVELS['bench_force_amps']
for i, force in enumerate(levels):
    sel = {} if i == F.X.BASE['bench_force_amps'] else {'bench_force_amps': i}
    name = 'base' if not sel else f'bench_force_amps={i}'
    S = np.mean([np.load(f'out/walk__mean_r{r}_{name}.npz')['hip|flex|z|None|0.0'].astype(float) for r in range(5)], 0)
    ok = np.isfinite(S)
    Sd = np.maximum(np.interp(G, G[ok], S[ok]) - T.N0, 0) / Tm
    rms = [np.sqrt(np.trapezoid(np.where(G >= lo, Sd, 0), G)) for lo in (0.3, 2.5)]
    di = K[K.sel.astype(str) == json.dumps(sel)].di.mean()
    print(f'   force {str(force):>24s}  0.3-50 Hz {rms[0]:.3f} m/s2  2.5-50 Hz {rms[1]:.3f} m/s2  wrist index {di:.1f}')

print('2. copies of T1 at the hip against walking speed, and ordinary transmissibility at T1')
for v in range(5):
    c = H.apply_gait_stage(P.sel_cfg({} if v == 2 else {'walk_speed': v}))
    p = T.Tn(c, 'switch', 'hip', np.array([12.291]))[:, 0]
    print(f"   {c['walk_speed']} m/s  stride {c['pacing_freq'] / 2:.3f} Hz  copies / unshifted power {p.sum() / p[T.NH] - 1:.2f}")
for part in ('wrist', 'hip'):
    print(f"   transmissibility at the {part} {np.sqrt(T.Tn(cfg, 'switch', part, np.array([12.291]))[T.NH, 0]):.3f}")

print('3. reduction of a computed peak by the Hann window (bias error)')


def bias(width, length):
    f = np.linspace(-60, 60, 1200001)
    x = f * length
    with np.errstate(divide='ignore', invalid='ignore'):
        w = (np.sinc(x) / (1 - x**2)) ** 2
    w[np.isclose(np.abs(x), 1)] = 0.25
    return 1 - np.sum(w / (1 + (2 * f / width) ** 2)) / np.sum(w)


for name, width in (('B1', 0.0721), ('B2', 0.288), ('T1', 0.728), ('B3', 1.226)):
    print(f'   {name}  crossing of 7.83 s {100 * bias(width, 7.833):.0f}%   window of 30 s {100 * bias(width, 30.0):.0f}%')

print('4. apparent mass of the standing model: resonance on two legs and on one leg, vertical leg stiffness 160 kN/m')
f = np.arange(0.5, 15, 0.01)
M, KF, CF, _, _ = ltp.body(dict(H.CONFIG))
for legs in ((1, 1), (1, 0)):
    a = []
    for q in f:
        w = 2 * np.pi * q
        z = 1.6e5 + 1j * w * 1400 * 8**0.5
        A = KF + 1j * w * CF - w**2 * np.diag(M) + 0j
        b = np.zeros(5, complex)
        for s in (0, 1):
            A[s, s] += legs[s] * z
            b[s] = legs[s] * z
        x = np.linalg.solve(A, b)
        a.append(abs((M * x).sum()) / M.sum())
    print(f'   {sum(legs)} leg(s): {f[int(np.argmax(a))]:.2f} Hz')
