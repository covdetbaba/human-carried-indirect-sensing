"""Write the tables of the paper to results/tables.json."""

from common import *
import pickle

T = {}


def f1(v):
    return f'{v:.1f}'.replace('-', '−')


def pm(c):
    return f1(c[0]) + (f' ± {c[1]:.1f}' if c[1] is not None else '')


T['TABLE1'] = dict(
    title='Baseline case and varied levels of the test program.',
    widths=[2.0, 0.62, 2.2, 1.68],
    align='lcll',
    head=[['Parameter', 'Baseline', 'Other levels', 'Basis of the levels']],
    rows=[
        [
            'Elastic modulus *E* (GPa)',
            '30.0',
            '21.0, 23.5, 25.7, 27.8, 29.7, 33.2, 34.7',
            'Concrete strengths from 20 to 70 MPa {{aci318,aci363}}',
        ],
        [
            'Density *ρ* (kg/m³)',
            '2400',
            '1800, 2300, 2500, 7850',
            'Lightweight and normal concrete, and one change of the mass only',
        ],
        [
            'Second moment of area *I* (10⁻³ m⁴)',
            '2.43',
            '0.72, 6.47, 11.24, 19.42',
            'Solid strips and precast slab beams {{pci}}',
        ],
        ['Damping ratio *ζ*, first two modes (%)', '2', '0.2, 1, 3, 6', 'Very low to high damping'],
        ['Span *L* (m)', '14', '8, 10.5, 18, 24', 'Short to long decks'],
        ['Width *W* (m)', '3.0', '2.0, 2.5, 3.5, 4.0', 'Narrow to wide decks'],
        ['Slab thickness *h* (m)', '0.20', '0.12, 0.15, 0.24, 0.30', 'Thin to thick slabs'],
        [
            'Shaker force per point and axis (N)',
            '800',
            '10, 30, 60, 90, 120, 150, 300, 600, 900',
            'Weak to strong vibration',
        ],
        ['Walking speed *v* (m/s)', '1.5', '0.5, 1.0, 2.0, 2.5', 'Slow to fast walking (Table A.1)'],
        [
            'Sensor noise density (µ*g*/√Hz)',
            '75',
            '20, 80, 320, 1280, 5120, 20 480, 81 920',
            'Smartwatch {{luleci_pino}}, and steps by a factor of four',
        ],
    ],
    note='The shaker force is given as its standard deviation. The area and the second moment of area follow the width and the thickness when these are changed. The second moment of area alone was varied at constant area. The density of 7850 kg/m³ changes only the mass and does not represent a steel deck. The highest noise levels exceed those of consumer devices and were included to find the limits of detection.',
)
M = [
    ('B1', 1.8023, 1.805, '1.802', 2.0),
    ('B2', 7.2091, 7.247, '7.210', 2.0),
    ('T1', 12.3022, 12.405, '12.291', 2.96),
    ('B3', 16.2204, 16.371, '16.152', 3.78),
    ('L1', 22.2735, 21.046, '22.439', 5.07),
    ('T2', 24.5853, 25.598, '24.866', 5.57),
    ('B4', 28.8361, 29.198, '–', 6.50),
    ('T3', 36.8306, 40.285, '37.208', 8.25),
    ('B5', 45.0559, 45.708, '–', 10.06),
]
T['TABLE2'] = dict(
    title='Modes of the baseline deck up to 46 Hz.',
    widths=[0.6, 1.0, 1.0, 1.1, 0.9, 1.0, 0.9],
    align='lcccccc',
    head=[
        [
            'Mode',
            'Beam model (Hz)',
            'Plate model (Hz)',
            'Ambient test (Hz)',
            'Damping ratio (%)',
            'Half-power bandwidth (Hz)',
            'Bandwidth / *f*~s~',
        ]
    ],
    rows=[
        [
            m,
            f'{a:.2f}',
            f'{b:.2f}',
            c if c == '–' else f'{float(c):.2f}',
            f'{z:.1f}',
            f'{2*z/100*a:.2f}',
            f'{2*z/100*a:.2f}',
        ]
        for m, a, b, c, z in M
    ],
    note='B, L, and T denote vertical bending, lateral bending, and torsion. The stride frequency *f*~s~ is 1.0 Hz in the baseline case. A dash marks modes that were not accepted in the ambient test. The beam model has a further torsional mode at 49.0 Hz, which was not accepted either, and the plate model has a second lateral mode at 46.9 Hz.',
)
T['TABLE3'] = dict(
    title='Springs and dashpots of the body model for one side of the body.',
    widths=[1.6, 0.78, 0.68, 0.78, 0.76, 0.6, 1.3],
    align='lcccccl',
    head=[
        [
            'Element and direction',
            'Reference mass (kg)',
            'Stiffness (kN/m)',
            'Damping (N s/m)',
            'Frequency (Hz)',
            'Damping ratio',
            'Source',
        ]
    ],
    rows=[
        ['Lower limb, walking, *x*', '75 (1)', '0.740', '140', '0.50', '0.30', 'Assumed'],
        ['Lower limb, walking, *y*', '75 (1)', '1.70', '300', '0.76', '0.42', '{{pena}}'],
        [
            'Lower limb, walking, *z*',
            '75 (1)',
            '20.0',
            '1400',
            '2.60',
            '0.57',
            '{{caprani}}, checked with {{chadefaux}}',
        ],
        dict(
            cells=['Lower limb, standing, *x*', '75 (2)', '0.015', '14', '0.10', '0.30', '{{matsumoto11,loram}}'],
            rule=True,
        ),
        ['Lower limb, standing, *y*', '75 (2)', '0.370', '94', '0.50', '0.40', '{{matsumoto11,loram}}'],
        ['Lower limb, standing, *z*', '75 (1)', '160', '3960', '7.35', '0.57', 'Adjusted to {{matsumoto98}}'],
        dict(cells=['Lumbar region, *x*', '37.5 (2)', '4.60', '177', '2.49', '0.30', 'Assumed'], rule=True),
        ['Lumbar region, *y*', '37.5 (2)', '3.00', '141', '2.01', '0.30', 'Assumed'],
        ['Lumbar region, *z*', '37.5 (1)', '60.0', '1600', '6.37', '0.53', 'Assumed'],
        dict(cells=['Upper limb, *x* and *y*', '3.75 (1)', '0.148', '9.4', '1.00', '0.20', '{{wagenaar}}'], rule=True),
        ['Upper limb, *z*', '3.75 (1)', '37.9', '264', '16.0', '0.35', '{{welcome}}'],
    ],
    note='The directions are *x* along the span, *y* across the deck, and *z* vertical. The frequency and the damping ratio are those of the reference mass on the number of elements given in parentheses. Published frequencies and damping ratios were converted to the constants of this model. The references are the sources of the frequencies. The damping ratios of the standing leg and of the upper limb in *x* and *y* were assumed.',
)
T['TABLE4'] = dict(
    title='Vertical response of the body model compared with measurements on walking people {{chadefaux}}.',
    widths=[2.42] + [0.68] * 6,
    align='lcccccc',
    head=[['Walking on a treadmill at 1.25 m/s', '2 Hz', '4 Hz', '6 Hz', '8 Hz', '10 Hz', '12 Hz']],
    rows=[
        [
            'Apparent mass, measured',
            '1.33 (0.38)',
            '0.90 (0.15)',
            '0.39 (0.07)',
            '0.25 (0.04)',
            '0.19 (0.03)',
            '0.15 (0.02)',
        ],
        ['Apparent mass, model, leg 20 kN/m', '1.51', '0.80', '0.42', '0.28', '0.21', '0.17'],
        ['Apparent mass, model, leg 160 kN/m', '1.21', '1.61', '0.94', '0.56', '0.40', '0.32'],
        [
            'Motion of the head, measured',
            '0.92 (0.15)',
            '0.41 (0.13)',
            '0.28 (0.11)',
            '0.31 (0.06)',
            '0.26 (0.06)',
            '0.21 (0.05)',
        ],
        ['Motion of the trunk–head segment, model', '1.54', '0.85', '0.46', '0.31', '0.23', '0.18'],
        dict(cells=['Walking in place', '5 Hz', '10 Hz', '15 Hz', '20 Hz', '25 Hz', '30 Hz'], bold=True, rule=True),
        dict(
            cells=[
                'Apparent mass, measured',
                '0.92 (0.08)',
                '0.29 (0.04)',
                '0.21 (0.06)',
                '0.13 (0.03)',
                '0.08 (0.01)',
                '0.07 (0.01)',
            ],
            rule=True,
        ),
        ['Apparent mass, model, leg 20 kN/m', '0.56', '0.22', '0.15', '0.12', '0.10', '0.09'],
        [
            'Motion of the lower back, measured',
            '1.19 (0.36)',
            '0.55 (0.11)',
            '0.26 (0.11)',
            '0.12 (0.05)',
            '0.09 (0.04)',
            '0.07 (0.05)',
        ],
        ['Motion of the trunk–head segment, model', '0.61', '0.24', '0.15', '0.12', '0.10', '0.08'],
    ],
    note='Apparent mass is normalized by the body mass, and motion is given as transmissibility relative to the floor. Measured values are means with standard deviations in parentheses for nine participants on the treadmill and seven walking in place. The model uses the reported step frequencies of 1.8 and 1.4 Hz and, unless stated otherwise, a leg stiffness of 20 kN/m.',
)
K['contact'] = K.contact.astype(str)
W = K[(K.set == 'walk') & (K.tau == 0) & K.part.isin(['wrist', 'hip']) & K.fam.isin(['B', 'T'])]
rows = []
mg = []
chk = {}
for lo, hi, nm in ((0, 2.5, '0.3–2.5'), (2.5, 20, '2.5–20'), (20, 25, '20–25'), (25, 50, '25–50')):
    x = W[(W.f >= lo) & (W.f < hi)]
    n = len(x[(x.contact == 'switch') & (x.rep == 0) & (x.part == 'hip')])
    r0 = len(rows)
    for c, cn in (('switch', 'Alternating'), ('mean', 'Average'), ('both', 'Two-foot'), ('left', 'One-foot'))[
        : 4 if lo == 2.5 else 2
    ]:
        y = x[x.contact == c].groupby(['rep', 'part'], observed=True).di.mean().unstack()
        a, b, g = ci(y.wrist, 6), ci(y.hip, 6), ci(y.wrist - y.hip, 6)
        chk[nm, c] = (a, b, g)
        cells = [nm if c == 'switch' else '', str(n) if c == 'switch' else '', cn, pm(a), pm(b), pm(g)]
        rows.append(dict(cells=cells, rule=(c == 'switch' and lo > 0)))
    mg += [(r0, len(rows) - 1, 0), (r0, len(rows) - 1, 1)]
T['TABLE6'] = dict(
    title='Mean index and wrist–hip gap by frequency band and contact condition for bending and torsional modes.',
    widths=[1.0, 0.8, 1.25, 1.15, 1.15, 1.15],
    align='lclccc',
    head=[['Band (Hz)', 'Modes', 'Foot contact', 'Wrist index', 'Hip index', 'Gap']],
    rows=rows,
    merge=mg,
    note='Values are means of five realizations with 95% confidence intervals. The one-foot condition was run in one realization. The number of modes is the total over the 52 cases in each realization.',
)
d = pd.read_pickle('work/scores.pkl')
d['contact'] = d.contact.astype(str)
TH = pickle.load(open('work/thresholds.pkl', 'rb'))
N = d[(d.set == 'walk') & (d.tau == 0) & (d.label == 'none') & (d.curve == 'sv1')]
s2 = pd.read_pickle('work/false_peaks.pkl')
s2 = s2[s2.free]
s1 = s2[(s2.n.abs() == 1) & (s2.f >= 2.5) & (s2.f <= 20)]
s2 = s2[s2.label == 'B1']


def rate(x, c, p):
    v = x[(x.contact == c) & (x.part == p)]
    return f"{100*(v.di>=TH['walk',p,'sv1']).mean():.1f}"


R = []
for nm, x in (
    ('One stride frequency below or above a mode between 2.5 and 20 Hz', s1),
    ('Two stride frequencies above B1', s2[s2.n == 2]),
    ('Three stride frequencies above B1', s2[s2.n == 3]),
    ('Four stride frequencies above B1', s2[s2.n == 4]),
    ('All mode-free frequencies', N),
):
    n = len(x[(x.contact == 'switch') & (x.part == 'hip')]) // 5
    R.append(
        [nm, f'{n}']
        + [rate(x, 'switch', p) for p in ('hip', 'wrist', 'torso', 'hipM')]
        + [rate(x, 'mean', p) for p in ('hip', 'wrist')]
    )
T['TABLE7'] = dict(
    title='Share of scores above the detection threshold (%) at frequencies where the deck has no mode.',
    widths=[2.3, 0.72, 0.62, 0.62, 0.62, 0.62, 0.5, 0.5],
    align='lccccccc',
    head=[
        ['', '', 'Alternating contact', '', '', '', 'Average contact', ''],
        ['Position relative to a mode', 'Points', 'One hip', 'Wrist', 'Trunk', 'Two hips', 'One hip', 'Wrist'],
    ],
    rows=R,
    hmerge=[(0, 2, 5), (0, 6, 7)],
    note='The number of points is the total over the 52 walking cases in each realization. Values are means of five realizations. The same thresholds were used for both contact conditions.',
)
T['TABLE8'] = dict(
    title='Guidance suggested by the simulations.',
    widths=[1.2, 3.25, 2.05],
    align='lll',
    top=True,
    split=True,
    head=[['Decision', 'Suggestion', 'Basis']],
    rows=[
        [
            'Position of the sensor',
            'When walking, wear the sensor on the wrist or the trunk, or combine two synchronized hip sensors. Avoid a single smartphone in a trouser pocket for modes between about 2.5 and 20 Hz.',
            'Detection of 78–80% compared with 52% (Fig. 15)',
        ],
        [
            'Modes above 25 Hz',
            'Prefer the hip or the trunk to the wrist, or use a sensor with lower noise.',
            'Wrist signal near the noise floor (Table 6)',
        ],
        [
            'Walk or stand',
            'Do both. Walk to cover modes with a node at mid-span, and stand to detect the other modes more reliably.',
            'Detection of 85–90% together compared with 50–79% for one activity (Section 3.6)',
        ],
        [
            'Weak vibration',
            'Rely on standing when the structure vibrates weakly, especially when its first mode lies close to the pacing frequency.',
            'T1 and B3 found in all realizations during standing and rarely during walking at the two lowest levels (Section 3.5.2)',
        ],
        [
            'Walking speed',
            'If only a hip sensor is available, walk slowly.',
            'Loss of 5.6 points at 0.5 m/s and 22.8 points at 1.5 m/s (Fig. 11(b))',
        ],
        [
            'Modes at risk',
            'Estimate the ratio 2*ζf*/*f*~s~. Modes with a ratio between 0.2 and 2.5 are blurred most at the hip.',
            'Loss of 17.5 points (Fig. 11(a))',
        ],
        [
            'Doubtful peaks',
            'Suspect any peak that lies a whole number of stride frequencies from a stronger peak. Repeat the crossing at another pace.',
            'Up to 68% of scores above the threshold (Table 7)',
        ],
        [
            'Step times',
            'Estimate the step times from the record itself. Errors of 20 ms make the removal of the gait lines fail.',
            'Index of 12 with the errors and 80 after the estimation at the wrist (Fig. 12(d))',
        ],
    ],
    note='The percentages are shares of the bending and torsional modes between 2.5 and 20 Hz that were detected at a false-alarm rate of 5%. The false-alarm rate of walking and standing together was 7–8%.',
)
R8 = json.load(open('results/conditions.json'))
q = lambda l, k: '{:.1f} ± {:.1f}'.format(*R8[f'mode|{l}|{k}'])
T['TABLE5'] = dict(
    title='Index of the modes of the baseline deck.',
    widths=[0.5] + [0.75] * 8,
    align='lcccccccc',
    head=[
        ['', 'Walking, alternating contact', '', '', '', 'Walking, average contact', '', 'Standing', ''],
        ['Mode', 'Wrist', 'Hip', 'Trunk', 'Two hips', 'Wrist', 'Hip', 'Wrist', 'Hip'],
    ],
    hmerge=[(0, 1, 4), (0, 5, 6), (0, 7, 8)],
    rows=[
        [l]
        + [
            q(l, k)
            for k in (
                'walk|switch|wrist',
                'walk|switch|hip',
                'walk|switch|torso',
                'walk|switch|hipM',
                'walk|mean|wrist',
                'walk|mean|hip',
                'stand|switch|wrist',
                'stand|switch|hip',
            )
        ]
        for l in ('B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3')
    ],
    note='Values are means of five realizations with 95% confidence intervals. L1 is scored on the lateral axis, and the other modes are scored on the first singular value.',
)
T['TABLEA1'] = dict(
    title='Parameters of the gait at the five walking speeds.',
    widths=[2.5] + [0.8] * 5,
    align='lccccc',
    head=[['Quantity', '0.5 m/s', '1.0 m/s', '1.5 m/s', '2.0 m/s', '2.5 m/s']],
    rows=[
        ['Pacing frequency *f*~p~ (Hz)', '1.550', '1.775', '2.000', '2.225', '2.450'],
        ['Stride frequency *f*~s~ (Hz)', '0.775', '0.888', '1.000', '1.113', '1.225'],
        ['Step length (m)', '0.32', '0.56', '0.75', '0.90', '1.02'],
        ['Duty factor', '0.68', '0.65', '0.62', '0.57', '0.52'],
        ['Cadence factor *λ*', '0.571', '0.786', '1.000', '1.214', '1.429'],
        ['Largest arm angle *Θ* (°)', '6.7', '13.3', '20.0', '26.7', '33.3'],
        ['Mean of the contact factor', '0.60', '0.56', '0.52', '0.50', '0.50'],
        ['Transition of the contact factor (s)', '0.100', '0.100', '0.100', '0.063', '0.016'],
        ['Analyzed record on the 14 m deck (s)', '26.5', '12.5', '7.8', '5.5', '4.1'],
    ],
    note='The duty factor is the share of the stride during which a foot is on the ground. The values at 0.5, 1.5, and 2.5 m/s were prescribed, and values between them are interpolated. The analyzed record is the crossing time without the discarded 1.5 s.',
)
T['TABLEB1'] = dict(
    title='Settings of the simulation and the signal processing.',
    widths=[1.55, 4.95],
    align='ll',
    top=True,
    split=True,
    head=[['Step', 'Setting']],
    rows=[
        ['Time integration', 'Constant average acceleration, time step of 1 ms'],
        [
            'Shaker forces',
            'Gaussian white noise with a fourth-order Butterworth low-pass filter at 75 Hz, independent at each point and in each direction. The points lie at *L*/4, *L*/2, and 3*L*/4, the outer two at 90% of the half-width of the deck. An additional vertical noise force of 5 N acts at each point.',
        ],
        [
            'Ambient vibration test',
            'Ten points at 0.2*L*, 0.3*L*, 0.5*L*, 0.7*L*, and 0.8*L* on both edges, noise density of 30 µ*g*/√Hz, duration of 1000 periods of the first mode and at least 120 s, sampling rate of 125 Hz, Hann windows of 4096 samples with 50% overlap',
        ],
        [
            'Reference modes',
            'Highest peak within 4% of the computed frequency or within four spectral lines, whichever is larger. The peak must have a prominence of at least 2 dB.',
        ],
        ['Lead-in', 'Three decay times of the first mode and at least 20 s'],
        [
            'Detection of gait lines',
            'Multiples of the stride frequency up to 76 Hz. The spectrum is computed against gait phase with Hann windows of up to 8192 samples. A line is kept when it exceeds the median of its surroundings by at least 6 dB.',
        ],
        [
            'Removal of gait lines',
            'Joint least-squares fit of sine and cosine terms to each axis, with at most 15% as many terms as samples',
        ],
        [
            'Cross-spectra',
            'Linear trend removed, Hann windows of up to 30 s with 50% overlap, zero-padded to 2^17^ samples',
        ],
        ['Frequency grid', '750 points from 0.3 to 50 Hz'],
        [
            'Smoothing',
            'Gaussian filters with standard deviations of 0.05 and 0.06 Hz, applied to the logarithm of the spectrum',
        ],
        [
            'Index',
            'Spectra rounded to 0.1 dB. The prominence is measured within two window widths on each side of the search window.',
        ],
        [
            'Theory',
            '33 frequencies in Eq. (6). Copies up to *n* = ±8 in Eq. (7), and up to ±14 for the vibration levels in Section 3.5.2.',
        ],
    ],
    note='',
)
json.dump(T, open('results/tables.json', 'w'), ensure_ascii=False, indent=1)
for r in T['TABLE5']['rows']:
    print(r)
for r in T['TABLE6']['rows']:
    print(r['cells'])
for r in R:
    print(r)
for r in T['TABLE2']['rows']:
    print(r)
