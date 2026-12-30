"""Large-size limit of the first conjugate time when all easy operators have one correlation function.

With nu the spectral measure of the easy operators, lam = w/(1+mu), nu' = w mu/(1+mu), the second
variation is singular exactly when the operator on L2(0,T) with kernel
    E(s,r) = - int dnu(w) (lam/2) cos(lam T/2 + nu' |s-r|) / sin(lam T/2)
has eigenvalue 1/mu (for T below 2 pi (1+mu)/max|w|, where the uncoupled directions are conjugate).
"""
import json
import numpy as np
from scipy.linalg import eigh, toeplitz


def gue_measure(m=160):
    """nodes and weights of the difference of two semicircle variables on [-2, 2]"""
    k = np.arange(1, m + 1) * np.pi / (m + 1)
    e, w = 2 * np.cos(k), 2 / (m + 1) * np.sin(k) ** 2
    om, wt = (e[:, None] - e[None, :]).ravel(), np.outer(w, w).ravel()
    keep = om > 1e-9                                     # nu is even: fold, and treat w = 0 separately
    return om[keep], 2 * wt[keep], wt[~(np.abs(om) > 1e-9)].sum()


def top(T, mu, om, wt, w0, n):
    h = T / n
    t = np.arange(n) * h
    lam, nup = om / (1 + mu), om * mu / (1 + mu)
    c = wt * lam / 2 / np.sin(lam * T / 2)
    col = np.zeros(n)
    for i in range(0, om.size, 2000):
        s = slice(i, i + 2000)
        col -= np.cos(lam[s, None] * T / 2 + nup[s, None] * t[None, :]).T @ c[s]
    col -= w0 / T                                        # the limit w -> 0 of the kernel
    return float(eigh(h * toeplitz(col), eigvals_only=True, subset_by_index=[n - 1, n - 1])[0])


def first_time(mu, om, wt, w0, n, Tmax, points=60):
    """smallest T < Tmax with mu * top eigenvalue = 1, or None"""
    f = lambda T: mu * top(T, mu, om, wt, w0, n) - 1
    a = Tmax / points
    for b in np.linspace(a, Tmax * 0.999, points)[1:]:
        if f(b) > 0:
            for _ in range(30):
                c = (a + b) / 2
                a, b = (a, c) if f(c) > 0 else (c, b)
            return (a + b) / 2
        a = b
    return None


if __name__ == "__main__":
    one = (np.array([2.0]), np.array([1.0]), 0.0)        # one easy eigen-operator with w = 2: T* <= pi
    for mu in (1.0, 6.0):
        T = first_time(mu, *one, 400, 2 * np.pi * (1 + mu) / 2)
        print(json.dumps(dict(check="single line w=2", mu=mu, T=T, expected=float(np.pi))), flush=True)
    om, wt, w0 = gue_measure()
    for mu in (1.0, 4.0, 16.0, 64.0):
        for n in (300, 600):
            end = np.pi * (1 + mu) / 2
            if end / n > 0.4:
                n = int(end / 0.25)
            T = first_time(mu, om, wt, w0, n, end)
            print(json.dumps(dict(mu=mu, n=n, T=T, end=float(end),
                                  T_over_1pmu=None if T is None else T / (1 + mu))), flush=True)
