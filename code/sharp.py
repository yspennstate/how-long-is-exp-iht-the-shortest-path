"""Penalty linear in T: check the identity behind it and the bound in the semicircle limit.

W[u](s) = 1/2 int_0^T sgn(s-r) e^{-iD(s-r)} u(r) dr. With v = u - V, V' = Lam v, V(0) = 0, and u in L:
    Q D W[u](s) = Q ( (D + i Lam) W[v](s) + (i/2) e^{iD(T-s)} V(T) ).
In the limit of large random matrices the correlation function of easy operators is
C(tau) = (J1(2 tau)/tau)^2, and the bound says  sup_u ||Q D W[u]||^2 / q(u) <= c T.
"""
import json
import numpy as np
from scipy.linalg import eigh, expm
from scipy.special import jv


def identity_error(seed, n=1200, T=7.0, lam=3.0):
    rng = np.random.default_rng(seed)
    d = 6
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    D = (A + A.conj().T) / 3
    basis, _ = np.linalg.qr(rng.normal(size=(d, 2)) + 1j * rng.normal(size=(d, 2)))
    Q = np.eye(d) - basis @ basis.conj().T
    h = T / n
    r = (np.arange(n) + 0.5) * h
    coef = rng.normal(size=(2, 4))
    u = np.array([basis @ (coef @ np.cos(np.arange(4) * x)) for x in r])        # u(r) in L
    V, state = np.zeros_like(u), np.zeros(d, complex)
    a = np.exp(-lam * h)
    for i in range(n):                                                          # V' = lam (u - V)
        V[i] = a ** 0.5 * state + (1 - a ** 0.5) * u[i]
        state = a * state + (1 - a) * u[i]
    v, VT = u - V, state
    w, U = np.linalg.eigh(D)

    def W(f, s):
        phase = np.exp(-1j * np.outer(s - r, w))
        rot = phase * (f @ U.conj())
        return 0.5 * h * U @ (np.sign(s - r) @ rot)

    worst = 0.0
    for s in r[[50, n // 3, n // 2, n - 70]]:
        s = s + h / 2                                   # between grid points, so that sgn is never 0
        lhs = Q @ D @ W(u, s)
        rhs = Q @ ((D + 1j * lam * np.eye(d)) @ W(v, s) + 0.5j * expm(1j * D * (T - s)) @ VT)
        worst = max(worst, np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs))
    return float(worst)


def correlation(t):
    """C, C', C'' for C = (J1(2t)/t)^2, series near 0."""
    t = np.asarray(t, float)
    small = np.abs(t) < 1e-2
    s = np.where(small, 1.0, t)
    f = jv(1, 2 * s) / s                                # f = rho-hat
    f1 = -2 * jv(2, 2 * s) / s                          # f' = -2 J2(2t)/t
    f2 = 2 * jv(2, 2 * s) / s ** 2 - 2 * (2 * jv(1, 2 * s) - 2 * jv(2, 2 * s) / s) / s + 4 * jv(2, 2 * s) / s ** 2
    f2 = -(3 / s) * f1 - 4 * f                          # f'' + (3/t) f' + 4 f = 0
    g = np.where(small, 1 - t ** 2 / 2, f)
    g1 = np.where(small, -t, f1)
    g2 = np.where(small, -1 + 0 * t, f2)
    return g * g, 2 * g * g1, 2 * (g1 * g1 + g * g2)


def ratio(T, step):
    n = int(round(T / step))
    h = T / n
    r = (np.arange(n) + 0.5) * h
    tau = r[:, None] - r[None, :]
    _, c1, c2 = correlation(tau)
    q = h * np.eye(n) + 0.5 * h * h * np.sign(tau) * c1
    F = np.sign(tau) * c1                               # <e, D W(s)> up to a phase
    full = 0.25 * h * h * (T - 2 * np.abs(tau)) * (-c2)
    G = full - 0.25 * h * h * h * (F.T @ F)
    top = eigh(G, q, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0]
    low = eigh(q / h, eigvals_only=True, subset_by_index=[0, 0])[0]
    return float(top), float(low)


if __name__ == "__main__":
    print(json.dumps(dict(identity_relative_error=max(identity_error(s) for s in range(3)))), flush=True)
    for T in (5, 10, 20, 40, 80):
        top, low = ratio(T, 0.1 if T > 40 else 0.05)
        print(json.dumps(dict(T=T, sup_ratio=top, ratio_over_T=top / T, smallest_q=low,
                              smallest_q_times_T2=low * T * T)), flush=True)
