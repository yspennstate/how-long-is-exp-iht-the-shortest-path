"""Where the Jacobi matrix of gue2 is singular near the limit, at two large penalties."""
import json
import numpy as np
from geom import Geometry, gue, local_strings

geo = Geometry(gue(3, 2), local_strings(3, 1))
for mu in (1024.0, 4096.0):
    f = geo.jacobi(mu)
    Ts = np.arange(17.6, 18.2, 0.004)
    sv = np.array([np.linalg.svd(f(T), compute_uv=False)[-2:][::-1] / T for T in Ts])
    mins = [i for i in range(1, len(Ts) - 1) if sv[i, 0] <= sv[i - 1, 0] and sv[i, 0] <= sv[i + 1, 0]]
    print(json.dumps(dict(mu=mu, minima=[[round(float(Ts[i]), 3), float("%.2e" % sv[i, 0]), float("%.2e" % sv[i, 1])] for i in mins],
                          typical=float("%.2e" % np.median(sv[:, 0])))), flush=True)
