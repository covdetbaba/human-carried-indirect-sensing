"""Draw the figures into figures/. Usage: python figures.py [spectra gap ...], with the names listed in ALL at the end of the file."""

import os, sys, json, pickle, numpy as np

ARGV = sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
import scoring as sc, pandas as pd
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import ci, band

OUT = HERE + '/figures/'
INK = '#2D2D2A'
MUT = '#6B6B64'
GRID = '#E4E3DB'
SAND = '#EFEDE4'
BL = '#2573D9'
OR = '#EE6A32'
TE = '#1A9A86'
PU = '#8A5FC0'
GY = '#9A9A92'
mpl.rcParams.update(
    {
        'font.family': 'Liberation Sans',
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Liberation Sans',
        'mathtext.it': 'Liberation Sans:italic',
        'mathtext.bf': 'Liberation Sans:bold',
        'mathtext.cal': 'Liberation Sans',
        'mathtext.sf': 'Liberation Sans',
        'mathtext.tt': 'Liberation Sans',
        'font.size': 8,
        'axes.labelsize': 8,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.5,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'lines.solid_capstyle': 'round',
        'hatch.linewidth': 0.5,
    }
)


def lab(ax, s, t, x=0, dy=5):
    ax.annotate(
        f'({s})',
        (x, 1),
        xytext=(0, dy),
        xycoords='axes fraction',
        textcoords='offset points',
        fontsize=9,
        fontweight='bold',
        ha='left',
        va='bottom',
    )
    ax.annotate(
        t,
        (x, 1),
        xytext=(17, dy),
        xycoords='axes fraction',
        textcoords='offset points',
        fontsize=8.5,
        ha='left',
        va='bottom',
    )


def save(f, n, dpi=600):
    n = f'Figure_{n}'
    f.savefig(OUT + n + '.png', dpi=dpi, facecolor='white')
    f.savefig(OUT + n + '.pdf', facecolor='white')
    plt.close(f)


G = sc.G
db = lambda v: 10 * np.log10(v)


def mean5(c, part, curve='sv1', nm='base'):
    return np.mean(
        [np.load(f'out/walk__{c}_r{r}_{nm}.npz')[f'{part}|flex|{curve}|None|0.0'].astype(float) for r in range(5)], 0
    )


R_, B_, TR, _ = sc.refs('walking', {})
HH = max(1 / TR, sc.DG)
R1, R2, R3, R5, R6 = [
    json.load(open(f'results/{n}.json')) for n in ('gap', 'sensitivity', 'detection', 'bandwidth', 'hip_loss')
]
THR = pickle.load(open('work/thresholds_single.pkl', 'rb'))
SINGLE = json.load(open('results/single_sensors.json'))


def body_contact():
    from PIL import Image
    import outline as VT

    f = plt.figure(figsize=(6.5, 4.95))
    a = f.add_axes([0, 0.31, 1, 0.69 * 1.0])
    W, _ = VT.add(a, 'data/body_model_outline.json.gz', crop=2040)
    a.set_xlim(0, W)
    a.set_ylim(2040, 0)
    a.set_aspect('equal')
    a.axis('off')
    import solver as F, spectra as P

    F.X._init()
    cfg = F.H.apply_gait_stage(P.sel_cfg({}))
    t = np.arange(0, 2.0, 0.002)
    gL, gR = [np.asarray(F.H.stance_weight(s, t, cfg, 'contact'), float) for s in 'LR']
    mu = 0.52
    C = [
        ('Alternating contact', gL, gR, 'walking'),
        ('Average contact', np.full_like(t, mu), np.full_like(t, mu), 'control 1'),
        ('Two-foot contact', np.ones_like(t), np.ones_like(t), 'control 2'),
        ('One-foot contact', np.ones_like(t), np.zeros_like(t), 'control 3'),
    ]
    for i, (n, l, r, w) in enumerate(C):
        ax = f.add_axes([0.075 + 0.235 * i, 0.085, 0.205, 0.135])
        same = np.allclose(l, r)
        ax.fill_between(t, 0, l, color=SAND, lw=0, zorder=0)
        ax.plot(t, l, color=INK, lw=1.6, zorder=3)
        ax.plot(t, r, color=OR if False else GY, lw=1.6, ls=(0, (2.2, 1.4)) if same else '-', zorder=4 if same else 2)
        ax.set_ylim(-0.06, 1.12)
        ax.set_xlim(0, 2)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '0.5', '1'] if i == 0 else [''] * 3)
        ax.set_xlabel('Time (s)', labelpad=1)
        ax.annotate(
            n,
            (0, 1),
            xytext=(0, 3),
            xycoords='axes fraction',
            textcoords='offset points',
            fontsize=7.8,
            fontweight='bold' if i == 0 else 'normal',
        )
        (
            ax.annotate(
                w,
                (1, 1),
                xytext=(0, 3),
                xycoords='axes fraction',
                textcoords='offset points',
                fontsize=7,
                color=MUT,
                ha='right',
            )
            if False
            else None
        )
        if i == 0:
            ax.set_ylabel('Contact factor', labelpad=2)
            ax.text(0.31, 0.42, 'left', ha='center', fontsize=7.2, color=INK)
            ax.text(0.81, 0.42, 'right', ha='center', fontsize=7.2, color=MUT)
        if i == 1:
            ax.text(1, 0.62, 'both feet 0.52', ha='center', fontsize=7.2, color=MUT)
        if i == 2:
            ax.text(1, 0.72, 'both feet 1', ha='center', fontsize=7.2, color=MUT)
        if i == 3:
            ax.text(1, 0.72, 'left', ha='center', fontsize=7.2, color=INK)
            ax.text(1, 0.1, 'right', ha='center', fontsize=7.2, color=MUT)
    f.text(0.003, 0.268, '(c)', fontsize=9, fontweight='bold')
    f.text(0.041, 0.268, 'Contact factors of the two feet at the baseline gait (stride 1 s)', fontsize=8.5)
    save(f, 5)


def scoring():
    z = np.load('out/walk__switch_r0_base.npz')
    f = plt.figure(figsize=(6.5, 2.75))
    i = [r[0] for r in R_].index('T1')
    fr = R_[i][1]
    a0, b0 = B_[i]
    res = {}
    for k, (part, c, nm) in enumerate((('wrist', BL, 'Wrist'), ('hip', OR, 'Hip'))):
        ax = f.add_axes([0.075 + 0.265 * k, 0.17, 0.225, 0.67])
        S, B = sc.smooth(sc.quant(z[f'{part}|flex|sv1|None|0.0'])), sc.smooth(sc.quant(z[f'{part}|rigid|sv1|None|0.0']))
        q = sc.mode(S, B, fr, a0, b0, HH)
        res[part] = q
        W = (max(G[0], min(a0, fr - 2 * HH)), max(b0, fr + 2 * HH))
        w = W[1] - W[0]
        m = (G >= 9.3) & (G <= 15.4)
        ax.axvspan(a0, b0, color='#E3E0D2', lw=0)
        ax.plot(G[m], db(S[m]), color=c, lw=1.5)
        ax.plot(G[m], db(B[m]), color=GY, lw=1.1)
        j = np.argmin(abs(G - q['fh']))
        pk = db(S[j])
        base = pk + 10 * np.log10(1 - q['Po'])
        ax.plot([q['fh']] * 2, [base, pk], color=INK, lw=1)
        ax.plot([q['fh'] - 0.55, q['fh'] + 0.55], [base, base], color=INK, lw=0.8)
        ax.plot(q['fh'], pk, 'o', ms=4, mfc='white', mec=INK, mew=0.9, zorder=5)
        ax.set_xlim(9.3, 15.4)
        ax.set_ylim(-66, -22)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_xticks([10, 12, 14])
        lab(ax, 'ab'[k], f'{nm}, mode T1')
        ax.text(0.05, 0.42, 'Index %.1f' % q['oi'], transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='top')
        ax.text(
            0.05, 0.33, 'prominence %.1f dB' % (pk - base), transform=ax.transAxes, fontsize=7.4, va='top', color=INK
        )
        if k == 0:
            ax.set_ylabel('PSD (dB re 1 (m/s²)²/Hz)')
            ax.text(15.3, db(B[m]).mean() + 1.2, 'rigid floor', ha='right', fontsize=7.2, color=MUT)
        else:
            ax.set_yticklabels([])
            ax.annotate(
                '',
                (11.29, -25.6),
                (12.29, -25.6),
                arrowprops=dict(arrowstyle='<->', lw=0.7, color=INK, shrinkA=0, shrinkB=0),
            )
            ax.annotate(
                '',
                (12.29, -25.6),
                (13.29, -25.6),
                arrowprops=dict(arrowstyle='<->', lw=0.7, color=INK, shrinkA=0, shrinkB=0),
            )
            ax.text(12.29, -25.1, 'sidebands at ±1 Hz', ha='center', va='bottom', fontsize=7.2)
    print({k: {a: round(float(b), 3) for a, b in v.items()} for k, v in res.items()})
    d = pd.read_pickle('work/scores_single.pkl')
    d = d[(d.curve == 'sv1') & (d.length == 'full') & d.part.isin(['hipL', 'hipR', 'wristL', 'wristR'])].copy()
    d['part'] = d.part.str[:-1]
    N = d[(d.set == 'walkcal') & (d.label == 'none')]
    K = band(d[(d.set == 'walk') & (d.contact == 'switch')])
    ax = f.add_axes([0.665, 0.17, 0.32, 0.67])
    x = np.linspace(0, 100, 401)
    ex = lambda v: [100 * (v >= t).mean() for t in x]
    for part, c, nm in (('wrist', BL, 'wrist'), ('hip', OR, 'hip')):
        ax.plot(x, ex(K[K.part == part].di.values), color=c, lw=1.6)
        ax.plot(x, ex(N[N.part == part].di.values), color=c, lw=1.1, ls=(0, (3, 1.6)))
        t = THR['walk', part, 'sv1']
        ax.plot([t, t], [0, 5], color=c, lw=1)
    ax.axhline(5, color=INK, lw=0.6, ls=(0, (1, 1.5)))
    ax.text(1, 7, '5%', fontsize=7.2, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103)
    ax.set_xlabel('Index threshold')
    ax.set_ylabel('Scores above threshold (%)')
    lab(ax, 'c', 'Modes and mode-free points', x=-0.02)
    ax.text(57, 88, 'modes, wrist', color=INK, fontsize=7.4, ha='left')
    ax.text(37, 63, 'modes,\nhip', color=INK, fontsize=7.4, ha='right')
    ax.text(12, 30, 'mode-free\npoints', color=INK, fontsize=7.4)
    save(f, 7)


MODES = [('B1', 1.802), ('B2', 7.210), ('T1', 12.291), ('B3', 16.152), ('T2', 24.866), ('T3', 37.208)]


def spectra():
    f = plt.figure(figsize=(6.5, 4.1))
    A = {c: {p: mean5(c, p) for p in ('wrist', 'hip')} for c in ('switch', 'mean')}
    for k, (p, c, nm) in enumerate((('wrist', BL, 'Wrist'), ('hip', OR, 'Hip'))):
        for j, (lo, hi, x0, w) in enumerate(((0.3, 50, 0.085, 0.44), (5, 18.5, 0.60, 0.395))):
            ax = f.add_axes([x0, 0.60 - 0.455 * k, w, 0.325])
            m = (G >= lo) & (G <= hi)
            ax.plot(G[m], db(A['mean'][p][m]), color=INK, lw=0.95, ls=(0, (3.2, 1.5)), zorder=2)
            ax.plot(G[m], db(A['switch'][p][m]), color=c, lw=1.45, zorder=3)
            ax.set_xlim(lo if j else 0, hi)
            yl = (-70, -4) if j == 0 else (-50, -21)
            ax.set_ylim(*yl)
            if j == 0:
                ax.set_ylabel('PSD (dB)')
            if k == 1:
                ax.set_xlabel('Frequency (Hz)')
            for l, fr in MODES:
                if lo <= fr <= hi:
                    ax.plot([fr] * 2, [yl[0], yl[0] + 0.035 * (yl[1] - yl[0])], color=MUT, lw=0.7)
                    ax.text(fr, yl[0] + 0.045 * (yl[1] - yl[0]), l, ha='center', va='bottom', fontsize=7, color=MUT)
            lab(ax, 'abcd'[2 * k + j], f'{nm}, 0.3–50 Hz' if j == 0 else f'{nm}, 5–18.5 Hz')
            if j == 1 and k == 1:
                for n in (-1, 1):
                    ax.axvline(12.291 + n, color=GY, lw=0.7, ls=(0, (1, 1.6)), zorder=1)
                ax.text(13.45, -23.4, 'T1 ± 1 Hz', fontsize=7, color=INK, ha='left')
    f.legend(
        [
            Line2D([], [], color=BL, lw=1.6),
            Line2D([], [], color=OR, lw=1.6),
            Line2D([], [], color=INK, lw=1, ls=(0, (3.2, 1.5))),
        ],
        ['Alternating contact, wrist', 'Alternating contact, hip', 'Average contact (no switching)'],
        loc='lower center',
        ncol=3,
        bbox_to_anchor=(0.53, -0.004),
        handlelength=2.4,
        columnspacing=1.8,
    )
    save(f, 8)


def cases():
    K = pd.read_pickle('work/known.pkl')
    K['contact'] = K.contact.astype(str)
    x = band(K[(K.set == 'walk') & (K.tau == 0) & K.part.isin(['wrist', 'hip'])])
    return x


def gap():
    x = cases()
    y = x.groupby(['contact', 'rep', 'case', 'part'], observed=True).di.mean().unstack()
    m = y.groupby(['contact', 'case'], observed=True).mean()
    f = plt.figure(figsize=(6.5, 2.95))
    ax = f.add_axes([0.075, 0.145, 0.405, 0.75])
    ax.plot([0, 100], [0, 100], color=INK, lw=0.7, ls=(0, (1, 1.6)))
    for c in m.loc['switch'].index:
        a, b = m.loc['switch'].loc[c], m.loc['mean'].loc[c]
        ax.plot([a.wrist, b.wrist], [a.hip, b.hip], color='#CFCDC2', lw=0.7, zorder=1)
    a = m.loc['switch']
    ax.plot(a.wrist, a.hip, 'o', ms=4.6, mfc=OR, mec='white', mew=0.6, zorder=3, clip_on=False)
    a = m.loc['mean']
    ax.plot(a.wrist, a.hip, 'D', ms=4, mfc='white', mec=INK, mew=0.8, zorder=4, clip_on=False)
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 101)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Wrist index')
    ax.set_ylabel('Hip index')
    lab(ax, 'a', '52 walking cases, 2.5–20 Hz')
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 20))
    ax.text(24, 27, 'equal', rotation=45, fontsize=7, color=MUT, ha='center', va='bottom')
    ax.legend(
        [
            Line2D([], [], marker='D', ls='', ms=4, mfc='white', mec=INK),
            Line2D([], [], marker='o', ls='', ms=4.8, mfc=OR, mec='white'),
        ],
        ['Average contact', 'Alternating contact'],
        loc='upper left',
        bbox_to_anchor=(0, 1.0),
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    ax = f.add_axes([0.60, 0.145, 0.39, 0.75])
    C = [
        ('switch', 'Alternating\ncontact', OR),
        ('mean', 'Average\ncontact', INK),
        ('both', 'Two-foot\ncontact', INK),
        ('left', 'One-foot\ncontact', INK),
    ]
    q = x.groupby(['contact', 'rep', 'part'], observed=True).di.mean().unstack()
    g = q.wrist - q.hip
    for i, (c, n, col) in enumerate(C):
        v = g.loc[c].values
        ax.plot(
            np.full(len(v), i) + np.linspace(-0.13, 0.13, len(v)) * (len(v) > 1),
            v,
            'o',
            ms=4.2,
            mfc=col if i == 0 else 'white',
            mec='white' if i == 0 else INK,
            mew=0.6 if i == 0 else 0.8,
            zorder=3,
        )
        if len(v) > 1:
            mu, h = ci(v)
            ax.plot([i + 0.3] * 2, [mu - h, mu + h], color=col, lw=1.3)
            ax.plot(i + 0.3, mu, 's', ms=4.4, color=col, mew=0)
            ax.text(i + 0.41, mu, f'{mu:.1f}', va='center', fontsize=8, fontweight='bold')
        else:
            ax.text(i + 0.14, v[0] + 0.7, f'{v[0]:.1f}', va='center', fontsize=8, fontweight='bold')
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlim(-0.4, 3.75)
    ax.set_ylim(-3, 20)
    ax.set_xticks(range(4))
    ax.set_xticklabels([c[1] for c in C])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Wrist minus hip index')
    lab(ax, 'b', 'Gap by contact condition')
    save(f, 9)


def theory():
    r, fs = pickle.load(open('work/theory.pkl', 'rb'))
    import theory_spectra as T, solver as F, spectra as P

    f = plt.figure(figsize=(6.5, 4.35))
    cfg = F.H.apply_gait_stage(P.sel_cfg({}))
    NH = T.NH
    S3 = (('hip', OR, 'hip'), ('trunk', TE, 'trunk'), ('wrist', BL, 'wrist'))
    DS = {'hip': '-', 'trunk': (0, (4, 1.4)), 'wrist': '-'}
    ax = f.add_axes([0.075, 0.625, 0.215, 0.30])
    fg = np.geomspace(0.5, 50, 160)
    ax.axhline(1, color=GRID, lw=0.8)
    for s, c, nm in S3:
        p = T.Tn(cfg, 'switch', s, fg)[NH] ** 0.5
        ax.plot(fg, p, color=c, lw=1.6, ls=DS[s])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.5, 50)
    ax.set_ylim(0.004, 3)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    ax.minorticks_off()
    ax.set_yticks([0.01, 0.1, 1])
    ax.set_yticklabels(['0.01', '0.1', '1'])
    ax.plot([12.291] * 2, [0.004, 0.0062], color=MUT, lw=0.7)
    ax.text(12.291, 0.0068, 'T1', ha='center', va='bottom', fontsize=7, color=MUT)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Transmissibility')
    lab(ax, 'a', 'Unshifted component')
    [
        ax.text(54, y, s, fontsize=7.6, ha='left', va='center')
        for s, y in (('hip', 0.135), ('trunk', 0.037), ('wrist', 0.0095))
    ]
    ax = f.add_axes([0.42, 0.625, 0.225, 0.30])
    n = np.arange(-3, 4)
    w = 0.27
    for k, (s, c, nm) in enumerate(S3):
        p = T.Tn(cfg, 'switch', s, np.array([12.291]))[:, 0]
        p = 100 * p / p[NH]
        q = p[NH - 3 : NH + 4].copy()
        q[3] = np.nan
        ax.bar(
            n + (k - 1) * w,
            q,
            width=w - 0.03,
            color=c,
            lw=0,
            label=nm.capitalize(),
            hatch='////' if s == 'trunk' else None,
            edgecolor='white' if s == 'trunk' else c,
        )
        print(s, 'sidebands/carrier', p.sum() / 100 - 1, np.round(p[NH - 4 : NH + 5], 1))
    ax.set_xticks(n)
    ax.set_xticklabels(['T1' if i == 0 else f'{i:+d}'.replace('-', '−') for i in n])
    ax.set_ylabel('Power relative to T1 (%)')
    ax.set_xlabel('Shift (stride frequencies)')
    ax.text(0, 2.5, '100', ha='center', fontsize=7.2, color=MUT)
    ax.set_ylim(0, 98)
    ax.legend(
        loc='upper left', ncol=3, handlelength=1, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.1, fontsize=7
    )
    lab(ax, 'b', 'Sidebands of mode T1')
    ax = f.add_axes([0.735, 0.625, 0.255, 0.30])
    fg = np.linspace(1, 50, 140)
    for s, c, nm in S3:
        p = T.Tn(cfg, 'switch', s, fg)
        ax.plot(fg, p.sum(0) / p[NH] - 1, color=c, lw=1.6, ls=DS[s])
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1.75)
    ax.set_xlabel('Frequency of deck motion (Hz)')
    ax.set_ylabel('Sidebands / unshifted power')
    ax.text(30, 1.2, 'hip', fontsize=7.6)
    ax.text(24, 0.11, 'trunk and wrist', fontsize=7.6)
    lab(ax, 'c', 'Power of all sidebands')
    ax = f.add_axes([0.075, 0.085, 0.915, 0.37])
    h = r['hip']
    m = (G >= 2.5) & (G <= 45)
    ax.plot(G[m], db(h['S']['switch'][m]), color=OR, lw=2.6, alpha=0.9)
    ax.plot(G[m], db(h['pred'][m]), color=INK, lw=1, ls=(0, (3, 1.3)))
    ax.plot(G[m], db(h['carrier'][m]), color=GY, lw=1.1)
    ax.set_xlim(2.5, 45)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('PSD (dB)')
    lab(ax, 'd', 'Vertical hip spectrum with alternating contact, baseline deck')
    ax.legend(
        [
            Line2D([], [], color=OR, lw=2.6),
            Line2D([], [], color=INK, lw=1, ls=(0, (3, 1.3))),
            Line2D([], [], color=GY, lw=1.1),
        ],
        ['Simulation', 'Theory, no fitted parameter', 'Theory without the sidebands'],
        loc='upper right',
        handlelength=2.6,
    )
    yl = ax.get_ylim()
    for l, fr in MODES[1:]:
        ax.text(fr, yl[0] + 1.0, l, ha='center', fontsize=7, color=MUT)
        ax.plot([fr] * 2, [yl[0], yl[0] + 0.7], color=MUT, lw=0.7)
    ax.set_ylim(*yl)
    save(f, 10)


def affected():
    f = plt.figure(figsize=(6.5, 2.6))
    ax = f.add_axes([0.075, 0.175, 0.50, 0.70])
    ax.axvspan(0.2, 2.5, color=SAND, lw=0)
    ax.axhline(0, color=INK, lw=0.7)
    for k, c, mk, nm, dx in (('hl', OR, 'o', 'hip', 1.0), ('wl', BL, 's', 'wrist', 1.06)):
        x = [t['r'] * dx for t in R5['bins']]
        y = [t[k][0] for t in R5['bins']]
        e = [t[k][1] for t in R5['bins']]
        ax.errorbar(
            x, y, e, fmt='-' + mk, color=c, ms=4.6, mfc=c, mec='white', mew=0.6, lw=1.3, elinewidth=0.9, capsize=0
        )
    ax.set_xscale('log')
    ax.set_xlim(0.05, 9)
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2.5, 5])
    ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2.5', '5'])
    ax.minorticks_off()
    ax.set_ylim(-9, 33)
    ax.set_xlabel('Half-power bandwidth of the mode / stride frequency')
    ax.set_ylabel('Index lost to switching')
    ax.text(0.245, 26, 'hip', fontsize=8)
    ax.text(0.245, -5.5, 'wrist', fontsize=8)
    lab(ax, 'a', 'All bending and torsional modes')
    ax = f.add_axes([0.68, 0.175, 0.31, 0.70])
    v = [0.5, 1, 1.5, 2, 2.5]
    ax.axhline(0, color=INK, lw=0.7)
    for k, c, mk, dx in (('hip', OR, 'o', -0.015), ('wrist', BL, 's', 0.015)):
        y = [R6[f'speed{i}'][k] for i in range(5)]
        ax.errorbar(
            np.array(v) + dx,
            [a[0] for a in y],
            [a[1] for a in y],
            fmt='-' + mk,
            color=c,
            ms=4.6,
            mec='white',
            mew=0.6,
            lw=1.3,
            elinewidth=0.9,
        )
    ax.text(1.68, 37, 'hip', fontsize=8)
    ax.text(1.62, -5.5, 'wrist', fontsize=8)
    ax.set_xlim(0.35, 2.65)
    ax.set_xticks(v)
    ax.set_ylim(-9, 56)
    ax.set_xlabel('Walking speed (m/s)')
    ax.set_ylabel('Index lost to switching')
    lab(ax, 'b', 'Baseline deck, 2.5–20 Hz')
    save(f, 11)


def sensitivity():
    K = pd.read_pickle('work/known.pkl')
    K['contact'] = K.contact.astype(str)
    b = band(K[(K.set == 'body') & (K.tau == 0) & K.part.isin(['wrist', 'hip'])]).copy()
    b['b'] = b.name.astype(str).str.split('_').str[1]
    h = b.groupby(['b', 'contact', 'part'], observed=True).di.mean().unstack([1, 2])
    A = h['switch']['wrist'] - h['switch']['hip']
    M = h['mean']['wrist'] - h['mean']['hip']
    o = A.sort_values().index
    f = plt.figure(figsize=(6.5, 4.5))
    ax = f.add_axes([0.075, 0.60, 0.40, 0.32])
    x = np.arange(1, len(o) + 1)
    for i, k in enumerate(o):
        ax.plot([i + 1] * 2, [M[k], A[k]], color='#CFCDC2', lw=0.9, zorder=1)
    ax.plot(x, M[o], 'D', ms=3.4, mfc='white', mec=INK, mew=0.75, zorder=3)
    ax.plot(x, A[o], 'o', ms=4.2, mfc=OR, mec='white', mew=0.5, zorder=4)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlim(0, 41)
    ax.set_ylim(-6, 54)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_xlabel('Random body-parameter set (sorted)')
    ax.set_ylabel('Wrist minus hip index')
    lab(ax, 'a', '40 sets of body parameters')
    ax.legend(
        [
            Line2D([], [], marker='o', ls='', ms=4.6, mfc=OR, mec='white'),
            Line2D([], [], marker='D', ls='', ms=3.8, mfc='white', mec=INK),
        ],
        ['Alternating contact', 'Average contact'],
        loc='upper left',
        handletextpad=0.2,
        borderaxespad=0.1,
        bbox_to_anchor=(0, 1.02),
    )
    ax = f.add_axes([0.59, 0.60, 0.40, 0.32])
    d = [0, 0.25, 0.5, 0.75, 1]
    y = [[0, 0]] + [R6[f'depth{q}']['hip'] for q in (0.25, 0.5, 0.75)] + [R6['depth1']['hip']]
    ax.axhline(0, color=INK, lw=0.7)
    ax.errorbar(
        d,
        [v[0] for v in y],
        [v[1] for v in y],
        fmt='-o',
        color=OR,
        ms=4.8,
        mec='white',
        mew=0.6,
        lw=1.3,
        elinewidth=0.9,
    )
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-4, 38)
    ax.set_xticks(d)
    ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('Switching depth (0 average, 1 alternating)')
    ax.set_ylabel('Hip index lost to switching')
    lab(ax, 'b', 'Depth of switching')
    ax = f.add_axes([0.075, 0.115, 0.40, 0.32])
    k = [0, 10, 30, 100, 300, 1000]
    fr = [np.sqrt(v * 1e3 / 7.5) / 2 / np.pi for v in k]
    y = [R6['depth1']['hip']] + [R6[f'pel{v}']['hip'] for v in k[1:]]
    ax.axhline(0, color=INK, lw=0.7)
    ax.errorbar(
        range(6),
        [v[0] for v in y],
        [v[1] for v in y],
        fmt='-o',
        color=OR,
        ms=4.8,
        mec='white',
        mew=0.6,
        lw=1.3,
        elinewidth=0.9,
    )
    ax.set_xticks(range(6))
    ax.set_xticklabels([f'{v}' for v in k])
    ax.set_xlabel('Stiffness of the left–right coupling (kN/m)')
    ax.set_ylabel('Hip index lost to switching')
    ax.set_ylim(-4, 38)
    ax.text(0.12, 35.5, 'separate thighs', fontsize=7.4, color=MUT, va='center')
    ax.text(5.1, 4.2, 'rigid pelvis', fontsize=7.4, color=MUT, ha='right', va='bottom')
    lab(ax, 'c', 'Coupling between the two hips')
    P = json.load(open('results/step_times.json'))
    ax = f.add_axes([0.59, 0.115, 0.40, 0.32])
    C = ['exact', 'raw20', 'ref20', 'ref20amp5']
    N = ['exact\nsteps', '20 ms\nerror', 'steps from\nthe record', '+ 5% step\namplitude']
    w = 0.2
    for j, (c, p, col, nm) in enumerate(
        (
            ('switch', 'wrist', BL, 'Wrist, alternating'),
            ('switch', 'hip', OR, 'Hip, alternating'),
            ('mean', 'wrist', BL, 'Wrist, average'),
            ('mean', 'hip', OR, 'Hip, average'),
        )
    ):
        v = [P[f'{q}|{c}|{p}'] for q in C]
        ax.bar(
            np.arange(4) + (j - 1.5) * w,
            v,
            width=w - 0.03,
            color=col if c == 'switch' else 'white',
            edgecolor=col,
            lw=0.9,
            label=nm,
        )
    ax.set_xticks(range(4))
    ax.set_xticklabels(N)
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Index, 2.5–20 Hz')
    ax.legend(
        ncol=2,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.04),
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1,
        labelspacing=0.2,
        fontsize=7,
    )
    lab(ax, 'd', 'Source of the step times', dy=6)
    save(f, 12)


def detection():
    from matplotlib.colors import LinearSegmentedColormap as LS

    cm = LS.from_list('t', ['#F4F2EB', '#BFDDD4', '#5FB3A1', '#1A7F6E', '#0F4F45'])
    L = ['B1', 'B2', 'T1', 'B3', 'L1', 'T2', 'T3']
    P = [('hip', 'one\nhip'), ('wrist', 'wrist'), ('torso', 'trunk'), ('hipM', 'two\nhips')]
    D = {
        'B1': '1st bending',
        'B2': '2nd bending',
        'T1': '1st torsion',
        'B3': '3rd bending',
        'L1': '1st lateral',
        'T2': '2nd torsion',
        'T3': '3rd torsion',
    }
    fr = {'B1': 1.80, 'B2': 7.21, 'T1': 12.29, 'B3': 16.15, 'L1': 22.44, 'T2': 24.87, 'T3': 37.21}
    f = plt.figure(figsize=(6.5, 3.15))
    ax = f.add_axes([0.235, 0.01, 0.76, 0.80])
    ax.set_xlim(0, 8.35)
    ax.set_ylim(len(L), 0)
    ax.axis('off')
    for i, l in enumerate(L):
        ax.text(-0.12, i + 0.5, f'{l}  {D[l]}', ha='right', va='center', fontsize=8, transform=ax.transData)
        for a, s in enumerate(('walk', 'stand')):
            for k, (p, n) in enumerate(P):
                x = k + a * 4.35
                v = SINGLE[f'mode|{s}|{l}'][p]
                no = l == 'L1' and p == 'wrist'
                c = 'white' if no else cm(v[0] / 100)
                ax.add_patch(plt.Rectangle((x + 0.03, i + 0.04), 0.94, 0.92, color=c, lw=0))
                ax.text(
                    x + 0.5,
                    i + 0.5,
                    '–' if no else f'{v[0]:.0f}',
                    ha='center',
                    va='center',
                    fontsize=8.6,
                    color='white' if (v[0] > 58 and not no) else INK,
                )
    for a, t in enumerate(('Walking', 'Standing at mid-span')):
        ax.text(2 + a * 4.35, -0.92, t, ha='center', va='bottom', fontsize=9, fontweight='bold')
        for k, (p, n) in enumerate(P):
            ax.text(k + a * 4.35 + 0.5, -0.1, n, ha='center', va='bottom', fontsize=7.8, linespacing=0.95)
    save(f, 15)


def workflow():
    from matplotlib.patches import FancyBboxPatch

    W, Ht = 6.5, 3.95
    f = plt.figure(figsize=(W, Ht - 0.2))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0.2, Ht)
    ax.axis('off')

    def box(x, y, w, h, t, b, fc=SAND, ec=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.05', fc=fc, ec=ec, lw=0.8))
        n = b.count('\n') + 1
        yy = y + h / 2 + 0.064 * n
        ax.text(x + w / 2, yy, t, ha='center', va='center', fontsize=8, fontweight='bold')
        ax.text(x + w / 2, yy - 0.085, b, ha='center', va='top', fontsize=7.2, linespacing=1.18, color=INK)

    def arr(p, q, **k):
        ax.annotate(
            '',
            q,
            p,
            arrowprops=dict(
                arrowstyle=k.get('s', '-|>'),
                lw=0.9,
                color=INK,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=7,
                connectionstyle=k.get('c', 'arc3'),
            ),
        )

    def poly(P):
        ax.plot(
            [p[0] for p in P[:-1]],
            [p[1] for p in P[:-1]],
            color=INK,
            lw=0.9,
            solid_capstyle='butt',
            solid_joinstyle='miter',
        )
        arr(P[-2], P[-1])

    w = 1.42
    X_ = [0.02, 1.70, 3.38, 5.06]
    C = ['Models', 'Simulations', 'Spectra', 'Evaluation']
    for x, t in zip(X_, C):
        ax.text(x + w / 2, Ht - 0.12, t, ha='center', va='center', fontsize=8.5, color=MUT)
        ax.plot([x, x + w], [Ht - 0.23] * 2, color=GY, lw=0.7)
    h = 0.62
    box(X_[0], 2.92, w, h, 'Deck', 'beam model with\nseven varied properties')
    box(X_[0], 2.10, w, h, 'Person', '15 degrees of freedom,\nwalking or standing')
    box(X_[0], 1.28, w, h, 'Foot contact', 'alternating, average,\ntwo-foot, one-foot', fc='#FBE3D8', ec=OR)
    box(X_[1], 2.10, w, h, 'Person on the deck', '20 records per case,\nfive realizations')
    box(X_[1], 2.92, w, h, 'Deck alone', 'ambient vibration test')
    box(X_[1], 1.28, w, h, 'Rigid floor', 'same person, steps,\nand sensor noise')
    box(X_[2], 2.92, w, h, 'Reference modes', 'frequency and\nhalf-power band')
    box(X_[2], 2.10, w, h, 'Sensor spectra', 'wrist, hip, trunk,\nand two hips')
    box(X_[2], 1.28, w, h, 'Background spectra', 'walking motion\nand sensor noise')
    box(X_[3], 2.10, w, h, 'Index of each mode', 'from 0 to 100')
    box(X_[3], 1.28, w, h, 'Detection threshold', '5% false alarms on\n100 calibration decks')
    box(X_[3], 0.46, w, h, 'Detected modes', 'by sensor position\nand activity')
    box(X_[1], 0.46, w, h, 'Theory', 'periodic contact factor,\nharmonic balance', fc='#FBE3D8', ec=OR)
    box(X_[2], 0.46, w, h, 'Predicted spectra', 'no fitted parameter', fc='#FBE3D8', ec=OR)
    g = X_[1] - X_[0] - w
    mid = lambda i: X_[i] + w + g / 2
    arr((X_[0] + w, 2.92 + h / 2), (X_[1], 2.92 + h / 2))
    arr((X_[0] + w, 2.10 + h / 2), (X_[1], 2.10 + h / 2))
    poly(
        [(X_[0] + w, 1.28 + h / 2), (mid(0), 1.28 + h / 2), (mid(0), 2.10 + h / 2 - 0.14), (X_[1], 2.10 + h / 2 - 0.14)]
    )
    ax.plot([mid(0)] * 2, [2.92 + h / 2, 2.10 + h / 2 + 0.14], color=INK, lw=0.9)
    arr((mid(0), 2.10 + h / 2 + 0.14), (X_[1], 2.10 + h / 2 + 0.14))
    ax.plot(mid(0), 2.92 + h / 2, 'o', ms=2.6, color=INK)
    for y in (2.92, 2.10, 1.28, 0.46):
        arr((X_[1] + w, y + h / 2), (X_[2], y + h / 2))
    arr((X_[2] + w, 2.10 + h / 2), (X_[3], 2.10 + h / 2))
    poly([(X_[2] + w, 2.92 + h / 2), (X_[3] + w / 2, 2.92 + h / 2), (X_[3] + w / 2, 2.10 + h)])
    poly(
        [(X_[2] + w, 1.28 + h / 2), (mid(2), 1.28 + h / 2), (mid(2), 2.10 + h / 2 - 0.14), (X_[3], 2.10 + h / 2 - 0.14)]
    )
    arr((X_[3] + w / 2, 2.10), (X_[3] + w / 2, 1.28 + h))
    arr((X_[3] + w / 2, 1.28), (X_[3] + w / 2, 0.46 + h))
    poly([(X_[0] + w / 2, 1.28), (X_[0] + w / 2, 0.46 + h / 2), (X_[1], 0.46 + h / 2)])
    x = X_[2] + w + 0.09
    ax.plot([X_[2] + w, x], [0.46 + h / 2] * 2, color=OR, lw=0.9)
    ax.plot([x] * 2, [0.46 + h / 2, 2.10 + 0.13], color=OR, lw=0.9)
    ax.annotate(
        '',
        (X_[2] + w, 2.10 + 0.13),
        (x, 2.10 + 0.13),
        arrowprops=dict(arrowstyle='-|>', lw=0.9, color=OR, shrinkA=0, shrinkB=0, mutation_scale=7),
    )
    ax.text(
        X_[2] + w / 2, 0.30, 'compared with the simulated spectra', ha='center', va='center', fontsize=7.2, color=MUT
    )
    save(f, 2)


def reference_modes():
    import solver as F, spectra as P

    F.X._init()
    cfg = P.sel_cfg({})
    b = F.X._W['db'].get_bench(cfg)
    r = F.H.benchmark_references(b, cfg)
    fb = np.asarray(b['f'], float)
    f = plt.figure(figsize=(6.5, 2.75))
    ax = f.add_axes([0.075, 0.165, 0.565, 0.72])
    C = {'all': np.asarray(b['sv1'], float), 'y': np.asarray(b['sv1_axis']['y'], float)}
    m = (fb >= 0.3) & (fb <= 50)
    ax.plot(fb[m], db(C['all'][m]), color=INK, lw=1.0)
    ax.plot(fb[m], db(C['y'][m]), color=TE, lw=1.0)
    yl = (-72, 0)
    for (l, fr), (a, c), cv in zip(r['refs'], r['bands'], r['curves']):
        k = 'all' if cv == 'all' else 'y'
        y = db(np.interp(fr, fb, C[k]))
        ax.plot(fr, y, 'o', ms=4.4, mfc='white', mec=INK if k == 'all' else TE, mew=1, zorder=5)
        ax.text(
            fr + (0.6 if l not in ('L1',) else -0.2),
            y + (2.2 if l not in ('T2', 'L1') else 3.0),
            l,
            fontsize=7.8,
            ha='left' if l != 'L1' else 'right',
            va='bottom',
        )
        print(l, round(fr, 3), np.round((a, c), 3), cv)
    ax.set_xlim(0, 50)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('First singular value (dB)')
    lab(ax, 'a', 'Ambient vibration test of the baseline deck')
    ax.legend(
        [Line2D([], [], color=INK, lw=1.1), Line2D([], [], color=TE, lw=1.1)],
        ['All 30 channels', 'Ten lateral channels'],
        loc='lower right',
        handlelength=1.8,
        bbox_to_anchor=(1, 0.12),
    )
    x = np.linspace(0, 14, 281)
    S = (('B1, L1, T1', 1), ('B2, T2', 2), ('B3, T3', 3))
    for i, (t, k) in enumerate(S):
        ax = f.add_axes([0.705, 0.665 - 0.25 * i + (0.02 if i == 0 else 0), 0.27, 0.20])
        y = np.sin(k * np.pi * x / 14)
        ax.fill_between(x, 0, y, color=SAND, lw=0)
        ax.axhline(0, color=GY, lw=0.7)
        ax.plot(x, y, color=INK, lw=1.4)
        ax.plot(
            7,
            np.sin(k * np.pi / 2) if k != 2 else 0,
            marker='*',
            ms=8,
            color=PU,
            mec='white',
            mew=0.5,
            zorder=5,
            clip_on=False,
        )
        ax.set_xlim(0, 14)
        ax.set_ylim(-1.5, 1.5)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(i == 2)
        ax.set_xticks([0, 3.5, 7, 10.5, 14] if i == 2 else [])
        ax.set_xticklabels(['0', '3.5', '7', '10.5', '14'] if i == 2 else [])
        ax.text(14, 1.62 if k == 3 else 1.35, t, ha='right', va='bottom' if k == 3 else 'top', fontsize=7.6)
        if i == 0:
            lab(ax, 'b', 'Shapes along the span')
        if i == 2:
            ax.set_xlabel('Position along the deck (m)')
    save(f, 4)


def one_record(part='wristL', i=0, axis=2):
    """first baseline crossing: vertical record, its deck-induced part, and spectra before and after the removal of the gait lines (same steps as in pipe.spectra)"""
    import solver as F, spectra as P

    H, X = F.H, F.X
    X._init()
    cfg = P.sel_cfg({}, 'walking', dict(rep_seed=0))
    S = list(cfg['sensors']) + ['torso']
    e = F.run_ensemble(cfg, S)
    g = F.run_ensemble(H.rigid_twin_cfg(cfg), S)
    p, q = e['passes'][i], g['passes'][i]
    fs = p['fs']
    n0 = len(p['clean3']['hipL']['X'])
    i0 = H._trim_index(p, n0)
    n = n0 - i0
    tau = p['tau']
    tr = tau[i0:] - tau[i0]
    f0 = 0.5 * p['fp']
    L = [c for c in H.comb_line_freqs(cfg, p['fp']) if c <= 0.49 * fs]
    tu = np.linspace(0, tr[-1], n)
    fst = (n - 1) / tr[-1]
    o = {}
    for s in part if isinstance(part, (list, tuple)) else [part]:
        A = np.empty((3, n))
        B = np.empty((3, n))
        A0 = np.empty((3, n))
        used = 0
        for a, ax in enumerate(P.AX):
            y = P.raw(p, s, ax, a, i, n0, fs, cfg, None)[i0:]
            b = P.raw(q, s, ax, a, i, n0, fs, cfg, None)[i0:]
            ln = sorted(
                set(P.detect(np.interp(tu, tr, y), fst, cfg, list(L)))
                | set(P.detect(np.interp(tu, tr, b), fst, cfg, list(L)))
            )
            k = [int(round(c / f0)) for c in ln]
            lo = [c for c in k if c * f0 <= 8]
            hi = [c for c in k if c * f0 > 8]
            lim = max(4, int(0.15 * n))
            while 2 * (len(lo) + len(hi)) > lim and hi:
                hi.pop()
            M = np.column_stack(
                [v for c in lo + hi for v in (np.sin(2 * np.pi * c * f0 * tr), np.cos(2 * np.pi * c * f0 * tr))]
            )
            A0[a] = y
            A[a] = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
            B[a] = b - M @ np.linalg.lstsq(M, b, rcond=None)[0]
            used = len(lo + hi) if a == axis else used
        sp = {k: H.record_csd(v, fs, cfg, nfft=P.NF) for k, v in (('before', A0), ('after', A), ('rigid', B))}
        o[s] = dict(
            t=np.arange(n) / fs,
            total=p['clean3'][s][P.AX[axis]][i0:],
            deck=(p['clean3'][s][P.AX[axis]] - q['clean3'][s][P.AX[axis]])[i0:],
            f=sp['before'][0],
            lines=used,
            **{k: np.real(v[1][:, axis, axis]) for k, v in sp.items()},
        )
    return o, cfg, H


def gait():
    o, cfg, H = one_record(['wristL', 'hipL'])
    c = H.apply_gait_stage(dict(cfg))
    T = 2 / c['pacing_freq']
    t = np.arange(0, 2.0, 0.001)
    W = c['body_mass'] * 9.81
    c0 = dict(c, gait_step_cv=0.0)
    F3 = H.gait_force3(c0, t, t)
    wL, wR = [np.asarray(H.stance_weight(s, t, c0), float) for s in 'LR']
    f = plt.figure(figsize=(6.5, 4.15))
    ax = f.add_axes([0.075, 0.60, 0.40, 0.32])
    FZ = W + F3[2]
    ax.fill_between(t, 0, wL * FZ, color=SAND, lw=0)
    ax.plot(t, wR * FZ, color=GY, lw=1.4)
    ax.plot(t, wL * FZ, color=INK, lw=1.4)
    ax.axhline(W, color=INK, lw=0.7, ls=(0, (1, 1.6)))
    ax.text(1.405, W + 22, 'body\nweight', fontsize=7.2, ha='center', va='bottom', linespacing=0.95, color=INK)
    ax.set_xlim(0, 2)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'])
    ax.set_ylim(0, 1330)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Vertical force (N)')
    ax.text(0.31, 250, 'left foot', ha='center', fontsize=7.4)
    ax.text(0.81, 250, 'right foot', ha='center', fontsize=7.4, color=INK)
    lab(ax, 'a', 'Walking force under each foot')
    ax = f.add_axes([0.59, 0.60, 0.40, 0.32])
    z = o['hipL']
    k = z['t'] <= 4
    ax.plot(z['t'][k], z['total'][k], color=OR, lw=1.0)
    ax.plot(z['t'][k], z['deck'][k], color=INK, lw=0.9)
    ax.set_xlim(0, 4)
    ax.set_xticks(range(5))
    ax.set_ylim(-6.6, 9.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Acceleration (m/s²)')
    lab(ax, 'b', 'Vertical record of the left hip')
    ax.legend(
        [Line2D([], [], color=OR, lw=1.2), Line2D([], [], color=INK, lw=1.1)],
        ['whole record', 'part caused by the deck motion'],
        loc='upper right',
        ncol=2,
        handlelength=1.5,
        columnspacing=1.2,
        borderaxespad=0.1,
        fontsize=7.2,
    )
    print(
        'rms total and deck part',
        {
            s: (round(float(np.std(v['total'])), 3), round(float(np.std(v['deck'])), 3), v['lines'])
            for s, v in o.items()
        },
    )
    for j, (s, col, nm) in enumerate((('wristL', BL, 'Left wrist'), ('hipL', OR, 'Left hip'))):
        ax = f.add_axes([0.075 + 0.515 * j, 0.105, 0.40, 0.32])
        z = o[s]
        m = (z['f'] >= 0.3) & (z['f'] <= 25)
        ax.plot(z['f'][m], db(z['before'][m]), color=GY, lw=0.8)
        ax.plot(z['f'][m], db(z['rigid'][m]), color='#C9B98F', lw=0.8)
        ax.plot(z['f'][m], db(z['after'][m]), color=col, lw=1.1)
        ax.set_xlim(0, 25)
        ax.set_ylim(-92, 32)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD (dB)')
        lab(ax, 'cd'[j], f'{nm}, spectrum of one crossing')
        ax.legend(
            [
                Line2D([], [], color=GY, lw=1.2),
                Line2D([], [], color=col, lw=1.3),
                Line2D([], [], color='#C9B98F', lw=1.2),
            ],
            ['before removal', 'after removal', 'rigid floor, after removal'],
            loc='upper right',
            handlelength=1.5,
            labelspacing=0.2,
            borderaxespad=0.1,
            fontsize=7.2,
        )
    save(f, 6)


def conditions():
    R8 = json.load(open('results/conditions.json'))
    f = plt.figure(figsize=(6.5, 3.75))
    LV = [
        (
            'deck_zeta',
            [100 * R8[f'deck_zeta|{i}|walk|switch|wrist']['level'] for i in range(5)],
            'Damping ratio (%)',
            'Damping',
        ),
        (
            'bench_force_amps',
            [R8[f'level|{i}']['rms_above_2p5'] for i in range(10)],
            'Deck acceleration (m/s², rms)',
            'Vibration level',
        ),
        (
            'sens_noise',
            [R8[f'sens_noise|{i}|walk|switch|wrist']['level'] for i in range(8)],
            'Noise density (µ$g$/√Hz)',
            'Sensor noise',
        ),
    ]
    for r, (q, col, nm) in enumerate((('wrist', BL, 'Wrist index'), ('hip', OR, 'Hip index'))):
        for j, (p, x, xl, t) in enumerate(LV):
            ax = f.add_axes([0.075 + 0.318 * j, 0.60 - 0.435 * r, 0.275, 0.32])
            x = np.array(x)
            for c, k, ls, mk in (('mean', INK, (0, (3.2, 1.5)), 'D'), ('switch', col, '-', 'o')):
                v = [R8[f'{p}|{i}|walk|{c}|{q}']['di'] for i in range(len(x))]
                ax.errorbar(
                    x * (1.03 if c == 'mean' else 0.97),
                    [a[0] for a in v],
                    [a[1] for a in v],
                    fmt=mk,
                    ls=ls,
                    color=k,
                    ms=4.4 if c == 'switch' else 3.4,
                    mfc=col if c == 'switch' else 'white',
                    mec='white' if c == 'switch' else INK,
                    mew=0.6 if c == 'switch' else 0.8,
                    lw=1.3 if c == 'switch' else 0.95,
                    elinewidth=0.8,
                    zorder=3 if c == 'switch' else 2,
                )
            ax.set_xscale('log')
            ax.minorticks_off()
            ax.set_ylim(-3, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            if p == 'deck_zeta':
                ax.set_xlim(0.15, 8)
                ax.set_xticks([0.2, 1, 2, 3, 6])
                ax.set_xticklabels(['0.2', '1', '2', '3', '6'])
            elif p == 'sens_noise':
                ax.set_xlim(14, 120000)
                ax.set_xticks([20, 80, 320, 1280, 5120, 20480, 81920])
                ax.set_xticklabels(['20', '80', '320', '1280', '5120', '20k', '82k'], fontsize=6.9)
                ax.axvspan(60, 100, color=SAND, lw=0, zorder=0)
            else:
                ax.set_xlim(0.009, 0.6)
                ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
                ax.set_xticklabels(['0.01', '0.02', '0.05', '0.1', '0.2', '0.5'])
            if j == 0:
                ax.set_ylabel(nm)
            else:
                ax.set_yticklabels([])
            if r == 1:
                ax.set_xlabel(xl)
            lab(ax, 'abcdef'[3 * r + j], t)
    f.legend(
        [
            Line2D([], [], marker='o', ms=5, mfc=BL, mec='white', color=BL, lw=1.4),
            Line2D([], [], marker='o', ms=5, mfc=OR, mec='white', color=OR, lw=1.4),
            Line2D([], [], marker='D', ms=3.6, mfc='white', mec=INK, color=INK, lw=1, ls=(0, (3.2, 1.5))),
        ],
        ['Alternating contact, wrist', 'Alternating contact, hip', 'Average contact (no switching)'],
        loc='lower center',
        ncol=3,
        bbox_to_anchor=(0.53, -0.012),
        handlelength=2.6,
        columnspacing=1.8,
    )
    save(f, 13)


def weak():
    f = plt.figure(figsize=(6.5, 2.75))
    nm = 'bench_force_amps=1'
    st = lambda p: np.mean(
        [np.load(f'out/stand__r{r}_{nm}.npz')[f'{p}|flex|sv1|None|0.0'].astype(float) for r in range(5)], 0
    )
    for k, (p, c, t) in enumerate((('wrist', BL, 'Wrist'), ('hip', OR, 'Hip'))):
        ax = f.add_axes([0.075 + 0.475 * k, 0.245, 0.435, 0.64])
        m = (G >= 1) & (G <= 20)
        ax.plot(G[m], db(mean5('mean', p, nm=nm)[m]), color=INK, lw=0.95, ls=(0, (3.2, 1.5)), zorder=2)
        ax.plot(G[m], db(st(p)[m]), color=TE, lw=1.3, zorder=3)
        ax.plot(G[m], db(mean5('switch', p, nm=nm)[m]), color=c, lw=1.4, zorder=4)
        ax.set_xlim(1, 20)
        ax.set_xticks([5, 10, 15, 20])
        ax.set_ylim(-66, -17)
        ax.set_xlabel('Frequency (Hz)')
        lab(ax, 'ab'[k], f'{t}, shaker force 30 N')
        ax.set_ylabel('PSD (dB)') if k == 0 else ax.set_yticklabels([])
        for l, fr in MODES[:4]:
            ax.plot([fr] * 2, [-66, -64.4], color=MUT, lw=0.7)
            ax.text(fr, -64.2, l, ha='center', va='bottom', fontsize=7, color=MUT)
        S = mean5('switch', p, nm=nm)
        C = [2, 4, 6, 8, 10] if p == 'wrist' else [1, 2, 3, 4, 5, 6, 8]
        for n in C:
            x = 1.802 + n
            q = (G >= x - 0.42) & (G <= x + 0.42)
            y = db(S[q].max())
            ax.plot(G[q][S[q].argmax()], y + 2.2, marker='v', ms=3.6, color=INK, mew=0, zorder=6)
    f.legend(
        [
            Line2D([], [], color=BL, lw=1.5),
            Line2D([], [], color=OR, lw=1.5),
            Line2D([], [], color=INK, lw=1, ls=(0, (3.2, 1.5))),
            Line2D([], [], color=TE, lw=1.4),
            Line2D([], [], marker='v', ls='', ms=4, color=INK, mew=0),
        ],
        ['Walking, wrist', 'Walking, hip', 'Walking, average contact', 'Standing', 'Sidebands of B1'],
        loc='lower center',
        ncol=5,
        bbox_to_anchor=(0.53, -0.012),
        handlelength=2.0,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    save(f, 14)


ALL = [
    'workflow',
    'reference_modes',
    'body_contact',
    'gait',
    'scoring',
    'spectra',
    'gap',
    'theory',
    'affected',
    'sensitivity',
    'conditions',
    'weak',
    'detection',
]
if __name__ == '__main__':
    for n in ARGV or ALL:
        globals()[n]()
