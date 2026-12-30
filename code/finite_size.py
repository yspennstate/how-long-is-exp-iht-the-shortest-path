"""T_*(mu)/(1+mu) for GUE samples of growing size, from the operator E.

E is block Toeplitz, so it is applied by FFT and its top eigenvalue found by Lanczos; nothing of
size (dim L * steps)^2 is stored.  Usage: finite_size.py n [n ...]
"""
import json
import sys
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from geom import Geometry, gue, local_strings


def top(geo, N2, T, mu, M):
    h = T / M
    lags = np.arange(-(M - 1), M)
    D = geo.D
    zero = np.abs(D) < 1e-9
    lam, nup = D / (1 + mu), D * mu / (1 + mu)
    cot = np.where(zero, 0.0, 1 / np.tan(np.where(zero, 1.0, lam * T / 2)))
    d = geo.B.shape[1]
    K = np.empty((lags.size, d * d), complex)
    for i in range(0, lags.size, 128):
        lg = lags[i:i + 128]
        f = (lam / 2)[None, :] * np.exp(-1j * np.outer(lg * h, nup)) * (1j * np.sign(lg)[:, None] - cot[None, :])
        f[:, zero] = -1.0 / T
        K[i:i + 128] = h * (f @ N2)
    L = 2 * M
    ring = np.zeros((L, d, d), complex)
    ring[lags % L] = K.reshape(-1, d, d)
    Kf = np.fft.fft(ring, axis=0)

    def mv(x):
        g = np.fft.fft(x.reshape(M, d), n=L, axis=0)
        return np.fft.ifft(np.matmul(Kf, g[:, :, None])[:, :, 0], axis=0)[:M].ravel()

    op = LinearOperator((M * d, M * d), matvec=mv, dtype=complex)
    return float(eigsh(op, k=1, which="LA", tol=1e-7, ncv=48, return_eigenvectors=False)[0].real)


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]]:
        geo = Geometry(gue(n, 1), local_strings(n, 1))
        B = geo.B
        N2 = (B.conj()[:, :, None] * B[:, None, :]).reshape(B.shape[0], -1)
        ub = 2 * np.pi / geo.bandwidth
        for mu in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            t0 = time.time()
            M = int(max(120, np.ceil(ub * (1 + mu) / 0.2)))
            lo, hi = 0.55 * ub, 0.999 * ub
            if mu * top(geo, N2, lo * (1 + mu), mu, M) > 1 or M > 700:
                print(json.dumps(dict(n=n, mu=mu, ratio=None, M=M)), flush=True)
                continue
            for _ in range(11):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if mu * top(geo, N2, mid * (1 + mu), mu, M) > 1 else (mid, hi)
            print(json.dumps(dict(n=n, mu=mu, ratio=(lo + hi) / 2, two_pi_over_width=ub, width=float(geo.bandwidth),
                                  M=M, dim=int(B.shape[1]), sec=round(time.time() - t0, 1))), flush=True)
