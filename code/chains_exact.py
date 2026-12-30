"""Exact first conjugate times for nearest-neighbour chains and random matrices."""
import json, sys, time
from geom import Geometry, ising, gue, local_strings

n = int(sys.argv[1])
mus = [float(a) for a in sys.argv[2].split(",")]
for name in sys.argv[3].split(","):
    if name == "chaotic":
        H, strings = ising(n, 0.905, 0.809), local_strings(n, 2, geometric=True)
    elif name == "integrable":
        H, strings = ising(n, 1.0, 0.0), local_strings(n, 2, geometric=True)
    else:
        H, strings = gue(n, int(name[3:])), local_strings(n, 1)
    geo = Geometry(H, strings)
    lb = 6.283185307 / geo.bandwidth
    for mu in mus:
        t0 = time.time()
        T = geo.first_conjugate(mu, Tmax=min(geo.eigen_bounds(mu) * 1.02, 60 * lb))
        print(json.dumps(dict(n=n, case=name, mu=mu, T=T, lower=lb, upper=geo.eigen_bounds(mu),
                              sec=round(time.time() - t0, 1))), flush=True)
