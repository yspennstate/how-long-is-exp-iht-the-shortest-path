"""Large-penalty limit of T_* against 2 pi N (N-1) / (d Lambda) when the easy space has weight up to k.

Same computation as limit_scan.py with the weight bound as an argument.
Usage: limit_weight.py n seed k OMEGA lo hi [seconds]
"""
import json
import sys
import time
import numpy as np
from geom import Geometry, gue, local_strings
from limit_fourier import smallest

n, seed, k, OMEGA = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
lo, hi = float(sys.argv[5]), float(sys.argv[6])
budget = float(sys.argv[7]) if len(sys.argv) > 7 else 150
N = 2 ** n
geo = Geometry(gue(n, seed), local_strings(n, k))
d = int(geo.B.shape[1])
count = 2 * np.pi * N * (N - 1) / (d * geo.bandwidth)
t0 = time.time()
while True:
    T = (lo + hi) / 2
    v, _ = smallest(geo, T, OMEGA)
    if v < 0:
        hi = T
    else:
        lo = T
    print(json.dumps(dict(n=n, seed=seed, k=k, d=d, Lambda=round(float(geo.bandwidth), 3), count=round(float(count), 2),
                          lo=round(lo, 3), hi=round(hi, 3), sec=round(time.time() - t0, 1))), flush=True)
    if hi - lo <= 0.04 * lo or time.time() - t0 > budget:
        break
