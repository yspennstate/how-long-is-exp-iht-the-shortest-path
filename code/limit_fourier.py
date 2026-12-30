"""lim_{mu -> inf} T_*(mu) in Fourier modes.

With K(s) = sum_k a_k e^{i kappa_k s}/sqrt T, kappa_k = 2 pi k / T, a_k easy, the admissibility
condition is sum_k <m| a_k |n> / (w_mn + kappa_k) = 0 for every m != n and <m| a_0 |m> = 0, and on such K
q_T(K) = sum_k <a_k, M(kappa_k) a_k>,  M(x) = sum_w x/(x+w) P Pi_w P.  So T_*(inf) > T iff this
block-diagonal form is positive on the null space of the constraints.  Modes |kappa| <= OMEGA.
Usage: limit_fourier.py n seed [OMEGA]
"""
import json
import sys
import time
import numpy as np
from scipy.linalg import eigh, qr
from geom import Geometry, gue, local_strings


def smallest(geo, T, OMEGA):
    D, B = geo.D, geo.B
    d = B.shape[1]
    top = int(np.ceil(OMEGA * T / (2 * np.pi)))
    kap = 2 * np.pi * np.array([k for k in range(-top, top + 1)]) / T
    off = np.abs(D) > 1e-9
    w, R = D[off], B[off]                                   # one row <m| . |n> per frequency
    C = (R[:, None, :] / (w[:, None] + kap[None, :])[:, :, None]).transpose(0, 1, 2).reshape(w.size, -1)
    diagonal = np.zeros((int((~off).sum()), C.shape[1]), complex)
    diagonal[:, top * d:(top + 1) * d] = B[~off]               # <m| a_0 |m> = 0
    C = np.vstack([C, diagonal])
    C /= np.linalg.norm(C, axis=1)[:, None]
    Q, r, _ = qr(C.conj().T, mode="full", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(r))
    Z = Q[:, int((diag > 1e-9 * diag[0]).sum()):]
    W = np.einsum("wi,wj->wij", B.conj(), B)                # includes w = 0, where x/(x+w) = 1
    DZ = np.empty_like(Z)
    for i, x in enumerate(kap):
        Mx = np.tensordot(x / (x + D) if x != 0 else (~off).astype(float), W, axes=1)
        DZ[i * d:(i + 1) * d] = Mx @ Z[i * d:(i + 1) * d]
    H = Z.conj().T @ DZ
    return float(eigh(H, eigvals_only=True, subset_by_index=[0, 0])[0]), H.shape[0]


if __name__ == "__main__":
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    OMEGA = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    geo = Geometry(gue(n, seed), local_strings(n, 1))
    d = geo.B.shape[1]
    t0 = time.time()
    lo, hi, T = 3.0, None, 3.0 * 2
    while time.time() - t0 < 140:
        size = 2 * int(np.ceil(OMEGA * T / (2 * np.pi))) * d
        if size > 4200:
            break
        v, free = smallest(geo, T, OMEGA)
        print(json.dumps(dict(n=n, seed=seed, T=round(T, 3), smallest=float("%.3e" % v), free=free, sec=round(time.time() - t0, 1))), flush=True)
        if v < 0:
            hi = T
        else:
            lo = T
        if hi is not None and hi - lo < 0.01 * lo:
            break
        T = lo * 1.6 if hi is None else (lo + hi) / 2
    print(json.dumps(dict(n=n, seed=seed, N=2 ** n, dim=d, OMEGA=OMEGA, T_lower=round(lo, 2),
                          T_upper=None if hi is None else round(hi, 2))), flush=True)
