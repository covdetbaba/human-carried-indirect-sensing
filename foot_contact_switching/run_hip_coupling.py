"""Left-right hip coupling: 0 (two separate thighs) to stiff (one rigid pelvis). Theory for all values, simulation on the baseline deck, five realizations."""

import sys, run_controls as run2, numpy as np, time
from multiprocessing import Pool


def jobs():
    J = []
    for k in (1e4, 3e4, 1e5, 3e5, 1e6):
        for c in ('switch', 'mean'):
            J += [
                dict(
                    set='pelvis',
                    name=f'{c}_k{int(k/1e3)}_r{r}',
                    sel={},
                    mode='walking',
                    rep=r,
                    contact=c,
                    over=dict(k_pel=k),
                    extra=(c == 'switch'),
                )
                for r in range(5)
            ]
    return J


if __name__ == '__main__':
    t = time.time()
    with Pool(2) as p:
        for i, r in enumerate(p.imap_unordered(run2.job, jobs())):
            print(i, *r, flush=True) if i % 10 == 0 else None
    print('DONE %.0f s' % (time.time() - t))
