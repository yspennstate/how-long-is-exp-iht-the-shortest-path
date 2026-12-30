"""Certified conjugate-free times: random-matrix Hamiltonians against size, spin chains by momentum."""
import json, sys, time
import numpy as np
from corr import chain, sector_ops, site_op, Spectral, lowest_eigenvalue
from geom import gue


def bisect(spec, Tmax, cells_per_unit, tol):
    def pos(T):
        return lowest_eigenvalue(spec, T, max(24, int(np.ceil(cells_per_unit * T)))) > 0
    lo, hi = 0.5, 4.0
    while pos(hi):
        lo, hi = hi, 2 * hi
        if hi > Tmax:
            return lo, False
    while hi - lo > tol * lo:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pos(mid) else (lo, mid)
    return lo, True


def gue_case(n, seed, m=6):
    H = gue(n, seed) * 2.0                      # spectrum fills about [-2, 2]
    N = 2 ** n
    ops = [H / np.sqrt(np.trace(H @ H).real / N)]
    for j in range(m):
        o = site_op(n, {j % n: "XYZ"[(j // n) % 3]})
        h = ops[0]
        o = o - (np.trace(h @ o) / N) * h
        ops.append(o / np.sqrt(np.trace(o.conj().T @ o).real / N))
    spec = Spectral(H, ops, dw=2e-3)
    return bisect(spec, Tmax=96.0, cells_per_unit=3.0, tol=0.02)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "gue":
        for n in [int(a) for a in sys.argv[2:]]:
            for seed in (1, 2, 3):
                t0 = time.time()
                Tc, hit = gue_case(n, seed)
                print(json.dumps(dict(n=n, seed=seed, Tc=round(float(Tc), 3), turned_negative=hit,
                                      sec=round(time.time() - t0, 1))), flush=True)
    else:
        n = int(sys.argv[2])
        models = {"field only": (0.0, 1.0, 0.0), "integrable TFI": (1.0, 0.0, 1.0),
                  "mixed field": (0.905, 0.809, 1.0)}
        for name, (hx, hz, J) in models.items():
            H = chain(n, hx, hz, J)
            for q in (0, n // 2):
                t0 = time.time()
                spec = Spectral(H, sector_ops(n, 2, q))
                Tc, hit = bisect(spec, Tmax=8.0, cells_per_unit=14, tol=0.02)
                print(json.dumps(dict(model=name, n=n, k=2, q=q, Tc=round(float(Tc), 3),
                                      turned_negative=hit, sec=round(time.time() - t0, 1))), flush=True)
