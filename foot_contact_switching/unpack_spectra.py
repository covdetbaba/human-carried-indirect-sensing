"""Rebuild out/, out2/, and out3/ from the packed spectra in data/, so that the results can be recomputed without repeating the simulations.

Each curve is a power spectral density in (m/s^2)^2/Hz at 750 frequencies from 0.3 to 50 Hz. It is stored in steps of
0.1 dB below its own peak. Curve names in out/ and out2/ are position | flex or rigid | curve | noise level | step-time error, where flex
is the crossing of the deck, rigid is the same crossing on a rigid floor, and sv1 is the first singular value.
Curve names in out3/ (single sensors) are record length | position | flex or rigid | curve | noise level.
"""

import glob
import json
import lzma
import os

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
total = 0
for prefix in ('spectra', 'single'):
    with lzma.open(f'data/{prefix}_index.json.xz', 'rt') as f:
        index = json.load(f)
    steps = []
    for name in sorted(glob.glob(f'data/{prefix}_[0-9].npy.xz')):
        with lzma.open(name) as f:
            steps.append(np.load(f))
    steps = np.concatenate(steps)
    peak = np.array(index['peak'])
    assert len(steps) == len(peak), 'a file is missing in data/'
    for entry in index['files']:
        curves = {}
        for i, key in enumerate(entry['keys'], entry['first']):
            q = np.cumsum(steps[i].astype(int))
            curves[key] = np.where(q == 32767, np.nan, peak[i] * 10 ** (-q / 100.0)).astype(np.float32)
        os.makedirs(os.path.dirname(entry['file']), exist_ok=True)
        text = {k: json.dumps(entry[k]) for k in ('meta', 'stat') if k in entry}
        np.savez(entry['file'], **text, **curves)
    total += len(index['files'])
print(total, 'files written')
