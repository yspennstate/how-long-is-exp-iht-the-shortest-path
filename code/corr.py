"""Conjugate-free times from local autocorrelations alone (penalty mu -> infinity).

For K with values in the easy space L, on the time window [0, T],
    I_T(K) = int |K|^2 + (1/2) int int <K(r), k(r - s) K(s)> dr ds,
    k_ab(tau) = -i sgn(tau) <a, D exp(-i D tau) b>,   D = [H, .].
If I_T is positive definite there is no conjugate point in (0, T] (Theorem 3 of the paper).
Only the local correlation functions enter, so chains of 10-12 spins are cheap.
The easy space is split into momentum sectors of a periodic chain.
"""
import itertools
import numpy as np

SX = np.array([[0, 1], [1, 0]], float)
SZ = np.diag([1.0, -1.0])
SY = np.array([[0, -1j], [1j, 0]])
OPS = {"X": SX, "Y": SY, "Z": SZ}


def site_op(n, factors):
    """Tensor product with the given {site: letter}, identity elsewhere."""
    out = np.ones((1, 1))
    for j in range(n):
        out = np.kron(out, OPS[factors[j]] if j in factors else np.eye(2))
    return out


def chain(n, hx, hz, J=1.0):
    H = np.zeros((2 ** n, 2 ** n))
    for j in range(n):
        H += J * site_op(n, {j: "Z", (j + 1) % n: "Z"}).real
        H += hx * site_op(n, {j: "X"}).real + hz * site_op(n, {j: "Z"}).real
    return H


def patterns(k):
    """Translation classes of Pauli strings of range <= k, as letter tuples ('I' allowed inside)."""
    out = []
    for length in range(1, k + 1):
        for mid in itertools.product("IXYZ", repeat=max(length - 2, 0)):
            ends = list(itertools.product("XYZ", repeat=min(length, 2)))
            for e in ends:
                out.append((e[0],) if length == 1 else (e[0],) + mid + (e[1],))
    return out


def sector_ops(n, k, q):
    """Orthonormal basis (under tr/N) of momentum-q sums of range-k strings."""
    ops = []
    for pat in patterns(k):
        A = 0
        for j in range(n):
            fac = {(j + i) % n: c for i, c in enumerate(pat) if c != "I"}
            A = A + np.exp(2j * np.pi * q * j / n) * site_op(n, fac)
        ops.append(A / np.sqrt(n))
    return ops


class Spectral:
    """Frequency histogram W_ab(w) of <a, exp(i D tau) b> = sum_w W_ab(w) exp(i w tau)."""

    def __init__(self, H, ops, dw=2e-3):
        N = H.shape[0]
        E, V = np.linalg.eigh(H)
        D = (E[:, None] - E[None, :]).ravel()
        A = np.array([(V.conj().T @ (O @ V)).ravel() for O in ops]) / np.sqrt(N)
        half = int(np.ceil(np.abs(D).max() / dw)) + 2
        pos = D / dw + half
        lo = np.floor(pos).astype(int)
        frac = pos - lo
        size = 2 * half + 2
        d = len(ops)
        W = np.zeros((d, d, size), complex)
        for a in range(d):
            for b in range(d):
                prod = np.conj(A[a]) * A[b]
                for idx, wt in ((lo, 1 - frac), (lo + 1, frac)):
                    W[a, b] += np.bincount(idx, prod.real * wt, size) + 1j * np.bincount(idx, prod.imag * wt, size)
        used = np.flatnonzero(np.abs(W).max(axis=(0, 1)) > 1e-14)
        self.w = (used - half) * dw
        self.W = W[:, :, used]
        self.d = d

    def C(self, taus):
        ph = np.exp(1j * np.outer(taus, self.w))
        return np.einsum("tw,abw->tab", ph, self.W, optimize=True)

    def kernel(self, taus):
        """k(tau) for tau >= 0, with k(0) = 0."""
        ph = np.exp(-1j * np.outer(taus, self.w)) * self.w[None, :]
        k = -1j * np.einsum("tw,abw->tab", ph, self.W, optimize=True)
        k[taus == 0] = 0
        return k


def lowest_eigenvalue(spec, T, nt):
    """Smallest eigenvalue of I_T on nt time cells (midpoint rule)."""
    h = T / nt
    lags = np.arange(nt) * h
    k = spec.kernel(lags)
    d = spec.d
    M = np.zeros((nt, d, nt, d), complex)
    for j in range(nt):
        for l in range(j + 1):
            block = 0.5 * h * k[j - l]
            M[j, :, l, :] = block
            M[l, :, j, :] = block.conj().T
    M = M.reshape(nt * d, nt * d) + np.eye(nt * d)
    return float(np.linalg.eigvalsh(M)[0])


def certified_time(spec, Tmax, cells_per_unit=24, tol=0.02):
    """Largest T <= Tmax (bisection) for which I_T is still positive definite."""
    def positive(T):
        nt = max(16, int(np.ceil(cells_per_unit * T)))
        return lowest_eigenvalue(spec, T, nt) > 0

    if positive(Tmax):
        return Tmax, False
    lo, hi = 0.05, Tmax
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if positive(mid) else (lo, mid)
    return lo, True
