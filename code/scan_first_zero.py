"""Scan below every stored first conjugate time with a fine step, to check that each is the first zero."""
import json
import sys
import time
import numpy as np
from geom import local_strings, Geometry
from scale import cases

t0 = time.time()
for n in (3, 4):
    geos = {name: (H, strings) for name, H, strings in cases(n)}
    rows = [json.loads(line) for line in open(f"scale_n{n}.jsonl")]
    built = {}
    for r in rows:
        if r.get("T") is None or time.time() - t0 > 420:
            continue
        if r["case"] not in built:
            built[r["case"]] = Geometry(*geos[r["case"]])
        geo = built[r["case"]]
        f = geo.jacobi(r["mu"])
        step = 0.008
        Ts = np.arange(0.97 * 2 * np.pi / geo.bandwidth, r["T"] - 0.012, step)
        sv = np.array([geo.smin(f, T) for T in Ts])
        early = []
        for i in range(1, len(Ts) - 1):
            if sv[i] <= sv[i - 1] and sv[i] <= sv[i + 1]:
                a, b = Ts[i - 1], Ts[i + 1]
                for _ in range(30):
                    c, e = a + 0.382 * (b - a), a + 0.618 * (b - a)
                    a, b = (a, e) if geo.smin(f, c) < geo.smin(f, e) else (c, b)
                if geo.smin(f, (a + b) / 2) < 1e-6:
                    early.append(round(float(a), 4))
        print(json.dumps(dict(n=n, case=r["case"], mu=r["mu"], T=round(r["T"], 4), scanned=len(Ts), earlier_zeros=early)), flush=True)
