"""Compare the lowest eigenvalue of the index form on Fourier modes with the Jacobi-equation conjugate time."""
import numpy as np
from geom import Geometry, gue, local_strings
from figures import index_matrix
geo = Geometry(gue(3, 1), local_strings(3, 1))
mu = 4.0
T = geo.first_conjugate(mu, Tmax=12.0)
print("T* from the Jacobi equation:", round(T, 4))
for fac in (0.95, 1.05, 1.25):
    for modes in (8, 14, 20):
        M = index_matrix(geo, mu, fac * T, modes, nq=600)
        print(f"T={fac}T*  modes={modes:2d}  lowest index eigenvalue {np.linalg.eigvalsh(M)[0]:+.5f}", flush=True)
