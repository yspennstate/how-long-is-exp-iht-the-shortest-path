"""Checks of the statements on 3 qubits (64-dimensional operator space)."""
import sys
import numpy as np
from geom import Geometry, ising, gue, local_strings, pauli

np.set_printoptions(linewidth=150)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3

cases = {
    "field only (sum Z), L = weight<=1": (ising(n, 0, 1.0, J=0.0), local_strings(n, 1)),
    "field only (sum Z), L = weight<=2": (ising(n, 0, 1.0, J=0.0), local_strings(n, 2)),
    "mixed field Ising, L = weight<=2": (ising(n, 0.9, 0.8), local_strings(n, 2)),
    "GUE, L = H + weight<=1": (gue(n, 1), local_strings(n, 1)),
}
for name, (H, strings) in cases.items():
    geo = Geometry(H, strings)
    lb = 2 * np.pi / geo.bandwidth
    print(f"== {name}: dim L = {geo.B.shape[1]}, 2pi/bandwidth = {lb:.4f}")
    prev = 0.0
    for mu in (0.0, 1.0, 4.0, 16.0, 64.0):
        ub = geo.eigen_bounds(mu)
        T = geo.first_conjugate(mu, Tmax=min(ub * 1.05, 60.0))
        flag = ""
        if T is not None:
            if T < lb - 1e-3: flag += " BELOW isoperimetric bound!"
            if T > ub + 1e-3: flag += " ABOVE eigen-operator bound!"
            if T < prev - 1e-3: flag += " NOT monotone in mu!"
            prev = T
        print(f"  mu={mu:6.1f}  T* = {T if T is None else round(T, 4)}   eigen-operator upper bound {ub:.4f}{flag}", flush=True)
