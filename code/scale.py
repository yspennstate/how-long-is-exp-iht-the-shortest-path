"""First conjugate time against penalty mu and size n, for three kinds of Hamiltonian."""
import json, sys, time
from geom import Geometry, ising, gue, local_strings

def cases(n):
    yield "gue1", gue(n, 1), local_strings(n, 1)
    yield "gue2", gue(n, 2), local_strings(n, 1)
    yield "chaotic", ising(n, 0.905, 0.809), local_strings(n, 2, geometric=True)
    yield "integrable", ising(n, 1.0, 0.0), local_strings(n, 2, geometric=True)

mus = [0.0, 1.0, 4.0, 16.0, 64.0, 256.0]
for n in [int(a) for a in sys.argv[1:]]:
    for name, H, strings in cases(n):
        geo = Geometry(H, strings)
        for mu in mus:
            t0 = time.time()
            ub = geo.eigen_bounds(mu)
            T = geo.first_conjugate(mu, Tmax=min(ub * 1.02, 40 * 6.2832 / geo.bandwidth))
            row = dict(n=n, case=name, mu=mu, T=T, lower=6.283185307 / geo.bandwidth, upper=ub,
                       dimL=int(geo.B.shape[1]), sec=round(time.time() - t0, 1))
            print(json.dumps(row), flush=True)
