"""Larger penalties by the Jacobi equation, and a finer grid for the limit."""
import json
from geom import Geometry, gue, local_strings
from check_sub import smallest

if __name__ == "__main__":
    for case, seed, guess in (("gue1", 1, 18.78), ("gue2", 2, 17.99)):
        geo = Geometry(gue(3, seed), local_strings(3, 1))
        for mu in (1024.0, 4096.0):
            try:
                T = geo.first_conjugate(mu, 1.1 * guess, step=0.1)
            except RuntimeError as e:
                T = str(e)
            print(json.dumps(dict(case=case, mu=mu, T=T)), flush=True)
        lo, hi = 0.97 * guess, 1.04 * guess
        for _ in range(12):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if smallest(geo, mid, 200) < 0 else (mid, hi)
        print(json.dumps(dict(case=case, M=200, T_limit=(lo + hi) / 2)), flush=True)
