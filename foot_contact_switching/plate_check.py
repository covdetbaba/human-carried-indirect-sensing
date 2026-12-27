# Independent plate check of the baseline spine beam: OpenSees ShellMITC4 on the equivalent rectangle
import openseespy.opensees as ops, numpy as np

E, nu, rho, L = 30e9, 0.3, 2400.0, 14.0


def run(b, t, nx, ny, Imatch=None):
    ops.wipe()
    ops.model('basic', '-ndm', 3, '-ndf', 6)
    n = lambda i, j: 1 + i * (ny + 1) + j
    for i in range(nx + 1):
        for j in range(ny + 1):
            ops.node(n(i, j), L * i / nx, -b / 2 + b * j / ny, 0.0)
    ops.section('ElasticMembranePlateSection', 1, E, nu, t, rho)
    e = 0
    for i in range(nx):
        for j in range(ny):
            e += 1
            ops.element('ShellMITC4', e, n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1), 1)
    for i in (0, nx):
        for j in range(ny + 1):
            ops.fix(n(i, j), 0, 1, 1, 0, 0, 0)
    ops.fix(n(0, ny // 2), 1, 0, 0, 0, 0, 0)
    lam = ops.eigen(24)
    f = np.sqrt(np.array(lam)) / 2 / np.pi
    out = []
    for k in range(24):
        W = np.array([[ops.nodeEigenvector(n(i, j), k + 1) for j in range(ny + 1)] for i in range(nx + 1)])
        w = W[:, :, 2]
        v = W[:, :, 1]
        if abs(v).max() > abs(w).max():
            typ = 'lateral/in-plane'
        else:
            sym = np.sum(w * w[:, ::-1]) / np.sum(w * w)
            i = np.unravel_index(abs(w).argmax(), w.shape)[0]
            r = w[i]
            mid = r[ny // 2]
            edge = 0.5 * (r[0] + r[-1])
            typ = ('bending' if sym > 0 else 'torsion') + (
                ' TRANSVERSE edge/mid %.2f' % (edge / mid) if sym > 0 and abs(edge / mid - 1) > 0.5 else ''
            )
        out.append((round(f[k], 3), typ))
    return [o for o in out if o[0] <= 52]


for nx, ny in ((56, 10), (112, 20)):
    print('equivalent rectangle 2.72 x 0.2203', nx, ny)
    [print('  ', o) for o in run(2.7230, 0.22034, nx, ny)]
print('nominal slab 3.0 x 0.20')
[print('  ', o) for o in run(3.0, 0.2, 112, 20)]
