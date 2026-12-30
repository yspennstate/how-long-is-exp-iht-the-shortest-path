"""First conjugate time of GUE samples at a very large penalty, to see how it grows with N = 2^n.

Uses the operator E (finite_size.top), so nothing of size N^4 is stored.  Positivity at T implies
positivity at every smaller T, so bisection is safe.  Usage: large_penalty.py n seed [mu]
"""
import json
import sys
import time
import numpy as np
from finite_size import top
from geom import Geometry, gue, local_strings

n, seed = int(sys.argv[1]), int(sys.argv[2])
mu = float(sys.argv[3]) if len(sys.argv) > 3 else 4096.0
h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
geo = Geometry(gue(n, seed), local_strings(n, 1))
N2 = (geo.B.conj()[:, :, None] * geo.B[:, None, :]).reshape(geo.B.shape[0], -1)
t0 = time.time()


def positive(T):
    return mu * top(geo, N2, T, mu, int(max(96, np.ceil(T / h)))) < 1


lo, hi = 2.0, 8.0
while positive(hi):
    lo, hi = hi, 2 * hi
    if hi > 2000 or time.time() - t0 > 300:
        break
while hi - lo > 0.02 * lo and time.time() - t0 < 500:
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if positive(mid) else (lo, mid)
    print(json.dumps(dict(n=n, seed=seed, mu=mu, lo=round(lo, 2), hi=round(hi, 2), sec=round(time.time() - t0, 1))), flush=True)
print(json.dumps(dict(n=n, seed=seed, mu=mu, N=2 ** n, dim=int(geo.B.shape[1]), T=round((lo + hi) / 2, 2), h=h,
                      T_over_N=round((lo + hi) / 2 ** (n + 1), 3), sec=round(time.time() - t0, 1))), flush=True)
