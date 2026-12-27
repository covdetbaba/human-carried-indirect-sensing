"""Quick check of an installation: simulate the baseline walking case again and compare it with the stored spectra."""

import glob
import json

import numpy as np
import run_controls as run2
import run_walk_stand as Q
from scoring import G

files = ('walk__switch_r0_base', 'walk__mean_r0_base', 'stand__r0_base')
stored = {f: dict(np.load(f'out/{f}.npz')) for f in files}
Q.OUT = run2.OUT = 'work/check__'
import os

for old in glob.glob('work/check__*'):
    os.remove(old)
for f in files:
    job = json.loads(str(stored[f]['meta']))
    run2.job(dict(job, noises=[None], taus=[0.0], extra=True))
    new = np.load(f'work/check__{f}.npz')
    for part in ('wrist', 'hip'):
        key = f'{part}|flex|sv1|None|0.0'
        d = 10 * np.log10(new[key] / stored[f][key])
        ok = np.isfinite(d) & (G < 49.9)
        print(f'{f:22s} {part:5s} largest difference {np.abs(d[ok]).max():.3f} dB (stored in 0.1 dB steps)')
