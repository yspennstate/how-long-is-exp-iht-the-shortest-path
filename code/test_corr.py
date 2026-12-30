"""Certified conjugate-free times of spin chains by momentum sector. Usage: test_corr.py n k"""
import json, sys, time
import numpy as np
from corr import chain, sector_ops, Spectral, certified_time, lowest_eigenvalue

n = int(sys.argv[1])
k = int(sys.argv[2])
models = {"field only": (0.0, 1.0, 0.0), "integrable TFI": (1.0, 0.0, 1.0),
          "mixed field": (0.905, 0.809, 1.0), "weak long. field": (1.4, 0.3, 1.0)}
for name, (hx, hz, J) in models.items():
    H = chain(n, hx, hz, J)
    for q in range(n // 2 + 1):
        t0 = time.time()
        spec = Spectral(H, sector_ops(n, k, q))
        Tc, hit = certified_time(spec, Tmax=8.0, cells_per_unit=20)
        print(json.dumps(dict(model=name, n=n, k=k, q=q, Tc=round(Tc, 3), turned_negative=hit,
                              sec=round(time.time() - t0, 1))), flush=True)
