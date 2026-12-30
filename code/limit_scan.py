"""Bisection for limit_fourier.smallest on a given bracket.  Usage: limit_scan.py n seed OMEGA lo hi"""
import json
import sys
import time
from geom import Geometry, gue, local_strings
from limit_fourier import smallest

n, seed, OMEGA = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
lo, hi = float(sys.argv[4]), float(sys.argv[5])
geo = Geometry(gue(n, seed), local_strings(n, 1))
t0 = time.time()
while True:
    T = hi if hi == lo else (lo + hi) / 2
    v, free = smallest(geo, T, OMEGA)
    if v < 0:
        hi = T
    else:
        lo = T
    print(json.dumps(dict(n=n, seed=seed, OMEGA=OMEGA, dim=int(geo.B.shape[1]), T=round(T, 2), positive=bool(v >= 0),
                          lo=round(lo, 2), hi=round(hi, 2), sec=round(time.time() - t0, 1))), flush=True)
    if hi - lo <= 0.04 * lo or time.time() - t0 > float(sys.argv[6] if len(sys.argv) > 6 else 150):
        break
