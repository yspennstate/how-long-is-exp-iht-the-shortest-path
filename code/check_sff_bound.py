"""Check E|tr exp(-iHa)|^2 <= C (N^2 a^-3 + a log(1+a)) for GUE, 1 <= a <= N, by the exact formula.

E tr f(H) = tr P f(X) and Var = (1/2) |[P, f(X)]|^2, with X = (b + b*)/sqrt(N) the oscillator
position and P the projection on the first N levels.
"""
import json
import numpy as np
from scipy.linalg import eigh_tridiagonal

for N in (50, 100, 200, 400):
    size = 6 * N
    off = np.sqrt(np.arange(1, size) / N)
    x, V = eigh_tridiagonal(np.zeros(size), off)
    worst_mean, worst_var, worst = 0.0, 0.0, 0.0
    for a in np.unique(np.concatenate([np.linspace(1, 10, 37), np.geomspace(10, N, 60)])):
        W = V[:N]                                      # rows of the first N levels
        U = (W * np.exp(1j * a * x)) @ V.T             # P exp(iaX), shape N x size
        mean = abs(np.trace(U[:, :N]))
        var = float(np.sum(np.abs(U[:, N:]) ** 2))     # = (1/2) |[P, exp(iaX)]|^2
        worst_mean = max(worst_mean, mean / (N * a ** -1.5))
        worst_var = max(worst_var, var / (a * np.log1p(a)))
        worst = max(worst, (mean ** 2 + var) / (N ** 2 * a ** -3 + a * np.log1p(a)))
    print(json.dumps(dict(N=N, sup_mean_over_N_a32=round(worst_mean, 4), sup_var_over_aloga=round(worst_var, 4),
                          sup_total=round(worst, 4))), flush=True)
