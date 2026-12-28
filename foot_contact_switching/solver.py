"""Fast version of human_di.run_case and run_ensemble: same inputs and algorithm, with the time loop in C (kern.c, kern2.c)."""

import os, sys, ctypes, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('REPO', os.path.dirname(HERE))  # this folder sits in the root of the repository
_a = sys.argv
sys.argv = ['x']
sys.path.insert(0, REPO + '/src')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import human_di as H, explorer as X, deck_bench as DB

sys.argv = _a
from scipy.sparse import csr_matrix

for _k in ('kern', 'kern2'):
    if not os.path.exists(f'{HERE}/{_k}.so'):
        __import__('subprocess').run(
            ['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', f'{HERE}/{_k}.so', f'{HERE}/{_k}.c', '-lm'],
            check=True,
        )
_l = ctypes.CDLL(HERE + '/kern.so')
D = np.ctypeslib.ndpointer(float, flags='C')
I = np.ctypeslib.ndpointer(np.int32, flags='C')
i = ctypes.c_int
_m = ctypes.CDLL(HERE + '/kern2.so')
d = ctypes.c_double
_l.coupled.argtypes = [i, D, I, I, D, D, i, D, D, i, i, d, D, D, D, D, D, D, D, D, D, D, d, d, i, d, d, I, D]
_m.coupled_batch.argtypes = [
    i,
    i,
    D,
    I,
    I,
    D,
    D,
    i,
    D,
    D,
    i,
    I,
    i,
    d,
    D,
    D,
    D,
    D,
    D,
    D,
    D,
    D,
    D,
    D,
    d,
    d,
    i,
    d,
    d,
    I,
    D,
]
_bh = H.build_human


def _human(cfg):
    """human_di.build_human plus an optional left-right element between the two hip segments (k_pel, c_pel), same in x, y and z"""
    h = _bh(cfg)
    k = float(cfg.get('k_pel', 0) or 0)
    if k:
        c = float(cfg.get('c_pel', 2 * 0.3 * np.sqrt(k * 7.5)))
        for a in range(3):
            i, j = a, 3 + a
            for key, v in (('K_free', k), ('C_free', c), ('K', k), ('C', c)):
                M = h[key] = np.array(h[key], float)
                M[i, i] += v
                M[j, j] += v
                M[i, j] -= v
                M[j, i] -= v
    return h


H.build_human = _human
CONTACT = (
    None  # None: alternating contact. 'both': both feet always coupled. 'left': left foot always coupled, right never.
)


def contact(side, tau, cfg, seg):
    if CONTACT == 'both':
        return np.ones(len(tau))
    if isinstance(CONTACT, float):
        return 1.0 - CONTACT * (
            1.0 - np.asarray(H.stance_weight(side, tau, cfg, 'contact'), float)
        )  # partial depth of switching
    if CONTACT == 'left':
        return np.full(len(tau), 1.0 if side == 'L' else 0.0)
    if CONTACT == 'mean' or isinstance(
        CONTACT, (tuple, list)
    ):  # contact factor held at its stride average, or varied about it with reduced depth
        w = np.asarray(
            H.stance_weight(side, np.arange(8192) / 8192 * (2.0 / cfg['pacing_freq']), cfg, 'contact'), float
        ).mean()
        return (
            np.full(len(tau), w)
            if CONTACT == 'mean'
            else w + CONTACT[1] * (np.asarray(H.stance_weight(side, tau, cfg, 'contact'), float) - w)
        )
    return np.asarray(H.stance_weight(side, tau, cfg, 'contact'), float)


def feet(cfg, tau, seg):
    # vectorised human_di.foot_schedule (x position only)
    fp, v, beta = cfg['pacing_freq'], cfg['walk_speed'], cfg['duty_factor']
    sf = 0.5 * fp
    step = v / fp
    stride = v / sf
    out = []
    for off in (0.0, 0.5):
        ph = sf * tau - off
        n = np.floor(ph)
        fr = ph - n
        plant = v * ((n + off) / sf) + 0.5 * step
        s = (fr - beta) / (1 - beta)
        out.append(np.where(fr < beta, plant, plant + stride * (0.5 - 0.5 * np.cos(np.pi * s))))
    return np.array(out)


def run_case(cfg):
    cfg = H.apply_gait_stage(dict(cfg))
    stand = H.is_standing(cfg)
    B = H.build_deck(cfg)
    assert B['kind'] != 'shell'
    L, dt = cfg['deck_L'], cfg['run_dt']
    v = 0.0 if stand else float(cfg['walk_speed'])
    seg = H.human_segments(cfg)
    hum = H.build_human(cfg)
    Tl = H.ambient_lead_s(cfg, B)
    ntrim = int(round(Tl / dt)) if stand else 0
    ns = (int(round(float(cfg.get('stand_T', 60.0)) / dt)) + ntrim) if stand else int(round((L / v) / dt))
    t = np.arange(1, ns + 1) * dt
    nlead = 0 if stand else int(round(Tl / dt))
    text = (np.arange(1, nlead + ns + 1) * dt) if nlead else t
    Pw = 0.0 if stand else cfg['body_mass'] * H.G_ACC
    tau = t.copy() if stand else H.gait_clock(cfg, t)
    F3 = H.gait_force3(cfg, t, tau)
    ag = H.gait_kinematics(cfg, t, tau, seg, F3)
    rigid = bool(cfg.get('rigid_base', False))
    assert str(cfg.get('gait_contact', 'ramp')) != 'switch'
    acc = np.zeros((ns, 15))
    if not rigid:
        S = H.DeckSolver(B, dt)
        assert S.Mdiag is not None
        n = S.neq
        pts, Hx = H.bench_force_histories3(cfg, text)
        P = []
        Q = []
        for j, pt in enumerate(pts):
            for a in range(3):
                if np.any(Hx[j, a] != 0):
                    e = np.zeros(3)
                    e[a] = 1.0
                    P.append(S.load_vector(pt['x'], pt['y'], e))
                    Q.append(Hx[j, a])
        GR = np.ascontiguousarray((S.G @ np.array(P).T).T) if P else np.zeros((1, n))
        Q = np.ascontiguousarray(Q) if P else np.zeros((1, nlead + ns))
        G = np.ascontiguousarray(0.5 * (S.G + S.G.T))
        C = csr_matrix(np.where(np.abs(S.C) > 0, S.C, 0))
        a1 = 0.5 / (0.25 * dt)
        a0 = 1 / (0.25 * dt * dt)
        Mh = np.diag(hum['M']).copy()
        Gh = np.linalg.inv(hum['K_free'] + a1 * hum['C_free'] + a0 * np.diag(Mh))
        hw = 0.5 * float(cfg.get('stance_width' if stand else 'step_width', 0.0) or 0.0)
        fy = np.array([float(B['yw']) + hw, float(B['yw']) - hw])
        if stand:
            fx = np.full((2, ns), float(cfg.get('stand_x_frac', 0.5)) * L)
            w = np.full((2, ns), 0.5)
            g = np.ones((2, ns))
        else:
            fx = feet(cfg, tau, seg)
            w = np.array([H.stance_weight(s, tau, cfg) for s in 'LR'])
            g = np.array([contact(s, tau, cfg, seg) for s in 'LR'])
        dof = np.array([S.dof[k + 1] for k in range(B['n_el'] + 1)], np.int32)
        c = np.ascontiguousarray
        _l.coupled(
            n,
            c(G),
            C.indptr.astype(np.int32),
            C.indices.astype(np.int32),
            c(C.data),
            c(np.array(S.Mdiag, float)),
            len(P),
            GR,
            Q,
            nlead,
            ns,
            dt,
            c(Gh),
            c(hum['C_free']),
            c(Mh),
            c(hum['kleg']),
            c(hum['cleg']),
            c(fx),
            fy,
            c(g),
            c(w),
            c(F3),
            Pw,
            L,
            B['n_el'],
            float(B['le']),
            float(B.get('ztop', 0.0)),
            c(dof),
            acc,
        )
    a3 = ag + acc.reshape(ns, 5, 3)
    if stand and ntrim:
        t, tau, a3 = t[ntrim:].copy(), tau[ntrim:].copy(), a3[ntrim:].copy()
    return dict(
        t=t,
        tau=tau,
        acc3=a3,
        fs=1.0 / dt,
        true_freqs=B['freqs'],
        mode_labels=B['labels'],
        fe_freqs=B['freqs'],
        more=B.get('more', []),
        f_body=hum['f_body'],
        f_body3=hum['f_body3'],
        xs=B['xs'],
        cfg=cfg,
        exc_x=0.0,
        seg=seg,
        crowd_members=[],
        standing=stand,
        x_stand=None,
        rayleigh=B['rayleigh'],
    )


def _prep(cfg, cache):
    """everything run_case computes before the time loop; the deck solver is shared by all records of one deck"""
    cfg = H.apply_gait_stage(dict(cfg))
    stand = H.is_standing(cfg)
    if 'B' not in cache:
        cache['B'] = H.build_deck(cfg)
        assert cache['B']['kind'] != 'shell'
        if not cfg.get('rigid_base', False):
            cache['S'] = H.DeckSolver(cache['B'], cfg['run_dt'])
    B = cache['B']
    L, dt = cfg['deck_L'], cfg['run_dt']
    v = 0.0 if stand else float(cfg['walk_speed'])
    seg = H.human_segments(cfg)
    hum = H.build_human(cfg)
    Tl = H.ambient_lead_s(cfg, B)
    ntrim = int(round(Tl / dt)) if stand else 0
    ns = (int(round(float(cfg.get('stand_T', 60.0)) / dt)) + ntrim) if stand else int(round((L / v) / dt))
    t = np.arange(1, ns + 1) * dt
    nlead = 0 if stand else int(round(Tl / dt))
    text = (np.arange(1, nlead + ns + 1) * dt) if nlead else t
    tau = t.copy() if stand else H.gait_clock(cfg, t)
    F3 = H.gait_force3(cfg, t, tau)
    ag = H.gait_kinematics(cfg, t, tau, seg, F3)
    r = dict(cfg=cfg, stand=stand, t=t, tau=tau, F3=F3, ag=ag, ns=ns, nlead=nlead, ntrim=ntrim, seg=seg, hum=hum)
    if not cfg.get('rigid_base', False):
        S = cache['S']
        pts, Hx = H.bench_force_histories3(cfg, text)
        P = []
        Q = []
        for j, pt in enumerate(pts):
            for a in range(3):
                if np.any(Hx[j, a] != 0):
                    e = np.zeros(3)
                    e[a] = 1.0
                    P.append(S.load_vector(pt['x'], pt['y'], e))
                    Q.append(Hx[j, a])
        r.update(P=np.array(P), Q=np.array(Q))
        if stand:
            r.update(
                fx=np.full((2, ns), float(cfg.get('stand_x_frac', 0.5)) * L),
                w=np.full((2, ns), 0.5),
                g=np.ones((2, ns)),
            )
        else:
            r.update(
                fx=feet(cfg, tau, seg),
                w=np.array([H.stance_weight(s, tau, cfg) for s in 'LR']),
                g=np.array([contact(s, tau, cfg, seg) for s in 'LR']),
            )
    return r


def run_ensemble(cfg, sensors, LN=8):
    n = max(1, int(cfg['n_passes']))
    stand = H.is_standing(cfg)
    trim = H.walk_trim_s(cfg)
    rep = int(cfg.get('rep_seed', 0) or 0)
    cache = {}
    pre = []
    for k in range(n):
        c = dict(cfg)
        c['gait_seed'] = int(cfg.get('gait_seed', 0)) + k + H.REP_GAIT * rep
        if k > 0 or rep:
            c['bench_seed'] = int(cfg.get('bench_seed', 11)) + 7919 * k + H.REP_BENCH * rep
        if k > 0 and not stand:
            r = np.random.default_rng(4000 + k + H.REP_SPEED * rep)
            c['walk_speed'] = cfg['walk_speed'] * (1 + r.uniform(-cfg['pass_speed_jitter'], cfg['pass_speed_jitter']))
        pre.append(_prep(c, cache))
    B = cache['B']
    accs = [np.zeros((p['ns'], 15)) for p in pre]
    if not cfg.get('rigid_base', False):
        S = cache['S']
        nq = S.neq
        G = np.ascontiguousarray(0.5 * (S.G + S.G.T))
        C = csr_matrix(np.where(np.abs(S.C) > 0, S.C, 0))
        dt = cfg['run_dt']
        a1 = 0.5 / (0.25 * dt)
        a0 = 1 / (0.25 * dt * dt)
        hum = pre[0]['hum']
        Mh = np.diag(hum['M']).copy()
        Gh = np.linalg.inv(hum['K_free'] + a1 * hum['C_free'] + a0 * np.diag(Mh))
        cc = np.ascontiguousarray
        hw = 0.5 * float(cfg.get('stance_width' if stand else 'step_width', 0.0) or 0.0)
        fy = np.array([float(B['yw']) + hw, float(B['yw']) - hw])
        dof = np.array([S.dof[k + 1] for k in range(B['n_el'] + 1)], np.int32)
        order = np.argsort([p['ns'] for p in pre])
        for b0 in range(0, n, LN):
            ix = order[b0 : b0 + LN]
            m = len(ix)
            nmax = max(pre[j]['ns'] for j in ix)
            nlead = pre[0]['nlead']
            nl = len(pre[0]['P'])
            assert all(pre[j]['nlead'] == nlead and np.array_equal(pre[j]['P'], pre[0]['P']) for j in ix)
            Hh = np.zeros((m, max(nl, 1), nlead + nmax))
            fx = np.zeros((m, 2, nmax))
            g = np.zeros((m, 2, nmax))
            w = np.zeros((m, 2, nmax))
            F3 = np.zeros((m, 3, nmax))
            out = np.zeros((m, nmax, 15))
            for a, j in enumerate(ix):
                p = pre[j]
                q = p['ns']
                Hh[a, :nl, : nlead + q] = p['Q']
                fx[a, :, :q] = p['fx']
                g[a, :, :q] = p['g']
                w[a, :, :q] = p['w']
                F3[a, :, :q] = p['F3']
            _m.coupled_batch(
                m,
                nq,
                cc(G),
                C.indptr.astype(np.int32),
                C.indices.astype(np.int32),
                cc(C.data),
                cc(np.array(S.Mdiag, float)),
                nl,
                cc(pre[0]['P']) if nl else np.zeros((1, nq)),
                Hh,
                nlead,
                np.array([pre[j]['ns'] for j in ix], np.int32),
                nmax,
                dt,
                cc(Gh),
                cc(hum['C_free']),
                cc(Mh),
                cc(hum['kleg']),
                cc(hum['cleg']),
                fx,
                fy,
                g,
                w,
                F3,
                0.0 if stand else cfg['body_mass'] * H.G_ACC,
                cfg['deck_L'],
                B['n_el'],
                float(B['le']),
                float(B.get('ztop', 0.0)),
                dof,
                out,
            )
            for a, j in enumerate(ix):
                accs[j] = out[a, : pre[j]['ns']]
    passes = []
    for p, ac in zip(pre, accs):
        k0 = p['ntrim']
        a3 = (p['ag'] + ac.reshape(p['ns'], 5, 3))[k0:]
        tau = p['tau'][k0:].copy()
        res = dict(t=p['t'][k0:], tau=tau, fs=1.0 / cfg['run_dt'], cfg=p['cfg'])
        c3 = {
            s: dict(
                X=a3[:, H.SENSOR_DOF[s], 0].copy(),
                Y=a3[:, H.SENSOR_DOF[s], 1].copy(),
                Z=a3[:, H.SENSOR_DOF[s], 2].copy(),
            )
            for s in sensors
        }
        passes.append(
            dict(
                clean={s: c3[s]['Z'] for s in sensors},
                clean3=c3,
                fs=res['fs'],
                standing=stand,
                trim_s=trim,
                fp=None if stand else p['cfg']['pacing_freq'],
                fp_real=None if stand else H.realised_cadence(res, trim_s=trim),
                tau=tau,
            )
        )
    x0 = passes[0]['clean'][sensors[0]]
    i0 = H._trim_index(passes[0], len(x0))
    grid = H.raw_psd(x0[i0:], passes[0]['fs'], cfg)[0]
    return dict(
        grid=grid,
        passes=passes,
        anim=None,
        standing=stand,
        cfg=pre[0]['cfg'],
        fe_freqs=B['freqs'],
        mode_labels=B['labels'],
        rayleigh=B['rayleigh'],
    )
