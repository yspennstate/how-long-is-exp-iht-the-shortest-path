"""Check of the stored crossing values: mu * top(E) must cross 1 there (first crossing of all)."""
import json
import numpy as np
from check_reduction import top
from geom import Geometry
from scale import cases

for n, mu, T, M in ((3, 1.0, 1.114179, 110), (4, 4.0, 1.357830, 80), (4, 16.0, 1.451865, 80)):
    H, strings = {name: (H, s) for name, H, s in cases(n)}["chaotic"]
    geo = Geometry(H, strings)
    vals = {f: round(float(mu * top(geo, f * T, mu, M)), 5) for f in (0.99, 1.01)}
    print(json.dumps(dict(n=n, mu=mu, T=T, M=M, dim=int(geo.B.shape[1]), mu_top_below=vals[0.99], mu_top_above=vals[1.01])), flush=True)
