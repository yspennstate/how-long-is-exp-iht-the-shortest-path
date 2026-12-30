"""The same scan for the four-qubit chains, refining any earlier zero it finds."""
import json
import time
import numpy as np
from geom import Geometry, gue, ising, local_strings
from scale import cases


def zeros_below(geo, mu, Tstar, step):
    f = geo.jacobi(mu)
    Ts = np.arange(0.97 * 2 * np.pi / geo.bandwidth, Tstar - 0.6 * step, step)
    sv = [geo.smin(f, T) for T in Ts]
    found = []
    for i in range(1, len(Ts) - 1):
        if sv[i] <= sv[i - 1] and sv[i] <= sv[i + 1]:
            a, b = Ts[i - 1], Ts[i + 1]
            for _ in range(30):
                c, e = a + 0.382 * (b - a), a + 0.618 * (b - a)
                a, b = (a, e) if geo.smin(f, c) < geo.smin(f, e) else (c, b)
            if geo.smin(f, (a + b) / 2) < 1e-6:
                found.append(float((a + b) / 2))
    return found


if __name__ == "__main__":
    t0 = time.time()
    rows = [json.loads(line) for name in ("exact_n4.jsonl", "exact_n4b.jsonl") for line in open(name)]
    built = {}
    for r in rows:
        if r.get("T") is None or time.time() - t0 > 450:
            continue
        if r["case"] not in built:
            H, strings = {name: (H, s) for name, H, s in cases(4)}[r["case"]]
            built[r["case"]] = Geometry(H, strings)
        geo = built[r["case"]]
        step = max((r["T"] - 2 * np.pi / geo.bandwidth) / 120, 0.002)
        print(json.dumps(dict(case=r["case"], mu=r["mu"], T=r["T"], earlier_zeros=zeros_below(geo, r["mu"], r["T"] - 0.001, step))), flush=True)
    geo = Geometry(*{name: (H, s) for name, H, s in cases(3)}["chaotic"])
    print(json.dumps(dict(n=3, case="chaotic", mu=1.0, zeros=zeros_below(geo, 1.0, 1.1345, 0.004))), flush=True)
