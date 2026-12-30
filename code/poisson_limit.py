"""lim_{mu -> inf} T_*(mu) for GUE and for Haar eigenvectors with independent eigenvalues (n = 3).

Same computation as limit_scan.py (Fourier modes, limit_fourier.smallest), different ensemble. The ratio of the
limit to the count 2 pi N (N-1) / (d Lambda) is printed for both.  Usage: poisson_limit.py n seed0 nseeds OMEGA
"""
import json
import sys
import time
import numpy as np
from geom import Geometry, gue, local_strings
from limit_fourier import smallest


def indep(n, seed):
    rng = np.random.default_rng(10_000 + seed)
    N = 2 ** n
    E = np.sqrt(2) * np.sqrt(rng.random(N)) * np.cos(2 * np.pi * rng.random(N))   # semicircle, radius sqrt 2
    E -= E.mean()
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Q, R = np.linalg.qr(A)
    Q = Q * (np.diag(R) / np.abs(np.diag(R)))
    return (Q * E) @ Q.conj().T


def bracket(geo, OMEGA, budget=120.0):
    t0 = time.time()
    lo, hi, T = 0.0, None, 6.0
    while time.time() - t0 < budget:
        v, _ = smallest(geo, T, OMEGA)
        if v < 0:
            hi = T
        else:
            lo = T
        if hi is not None and hi - lo <= 0.04 * hi:
            break
        T = 2 * lo if hi is None else 0.5 * (lo + hi)
    return lo, hi


if __name__ == "__main__":
    n, seed0, ns, OMEGA = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    N = 2 ** n
    for seed in range(seed0, seed0 + ns):
        for name, make in (("GUE", gue), ("independent", indep)):
            geo = Geometry(make(n, seed), local_strings(n, 1))
            d = geo.B.shape[1]
            lam = geo.bandwidth
            lo, hi = bracket(geo, OMEGA)
            count = 2 * np.pi * N * (N - 1) / (d * lam)
            print(json.dumps(dict(n=n, seed=seed, ens=name, d=int(d), Lambda=round(float(lam), 3), lo=round(lo, 2),
                                  hi=None if hi is None else round(hi, 2), count=round(float(count), 2),
                                  ratio_lo=round(lo / count, 3), ratio_hi=None if hi is None else round(hi / count, 3))),
                  flush=True)
