"""T_*(mu) Lambda / 2 pi (1+mu) at mu = 1, 2, 4 on three qubits: GUE against independent eigenvalues.

Easy space: H and the single-qubit Paulis, as in the paper's numerics. Usage: poisson_small_mu.py nseeds
"""
import json
import sys
import numpy as np
from geom import Geometry, gue, local_strings
from poisson_limit import indep

n = 3
for seed in range(1, int(sys.argv[1]) + 1):
    for name, make in (("GUE", gue), ("independent", indep)):
        geo = Geometry(make(n, seed), local_strings(n, 1))
        lam = geo.bandwidth
        out = {}
        for mu in (1.0, 2.0, 4.0):
            T = geo.first_conjugate(mu, 4.0 * 2 * np.pi * (1 + mu) / lam)
            out[f"mu{int(mu)}"] = None if T is None else round(T * lam / (2 * np.pi * (1 + mu)), 3)
        print(json.dumps(dict(seed=seed, ens=name, Lambda=round(float(lam), 3), **out)), flush=True)
