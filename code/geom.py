"""Conjugate points of the path exp(-iHt) in Nielsen's penalty metric.

Metric on su(2^n): G = 1 on the easy subspace L, G = 1 + mu on its complement.
A Jacobi field along exp(-iHt) with Phi(0) = 0 obeys
    Phi' = i*beta*Q D Phi + G^{-1} exp(iDs) m,     D = [H, .], beta = mu/(1+mu),
so Phi(T) = M(T) m and conjugate times are the T > 0 where M(T) is singular.
Everything is written in the eigenbasis of H, where D is diagonal.
"""
import itertools
import numpy as np
from scipy.linalg import expm

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli(label):
    out = np.ones((1, 1), complex)
    for c in label:
        out = np.kron(out, PAULI[c])
    return out


def local_strings(n, k, geometric=False):
    """Pauli strings of weight 1..k (optionally with support inside a window of k sites)."""
    out = []
    for w in range(1, k + 1):
        for sites in itertools.combinations(range(n), w):
            if geometric and sites[-1] - sites[0] >= k:
                continue
            for ops in itertools.product("XYZ", repeat=w):
                lab = ["I"] * n
                for s, o in zip(sites, ops):
                    lab[s] = o
                out.append("".join(lab))
    return out


def ising(n, hx, hz, J=1.0, periodic=False):
    H = 0
    for j in range(n if periodic else n - 1):
        lab = ["I"] * n
        lab[j] = lab[(j + 1) % n] = "Z"
        H = H + J * pauli(lab)
    for j in range(n):
        for h, op in ((hx, "X"), (hz, "Z")):
            lab = ["I"] * n
            lab[j] = op
            H = H + h * pauli(lab)
    return H


def gue(n, seed):
    rng = np.random.default_rng(seed)
    N = 2 ** n
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    H = (A + A.conj().T) / np.sqrt(8 * N)        # spectral radius tends to sqrt(2)
    H -= np.trace(H).real / N * np.eye(N)
    return H


class Geometry:
    def __init__(self, H, strings, include_H=True):
        N = H.shape[0]
        self.N = N
        self.E, V = np.linalg.eigh(H)
        self.D = (self.E[:, None] - self.E[None, :]).ravel()
        cols = [(V.conj().T @ pauli(s) @ V).ravel() / np.sqrt(N) for s in strings]
        if include_H:
            cols.append(np.diag(self.E).ravel() / np.linalg.norm(self.E))
        A = np.array(cols).T
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        self.B = U[:, s > 1e-9]                       # orthonormal basis of L
        self.P = self.B @ self.B.conj().T
        self.bandwidth = self.E[-1] - self.E[0]

    def jacobi(self, mu):
        """Return f(T) giving M(T) G, the map K(0) -> Phi(T)."""
        d = self.D.size
        beta = mu / (1.0 + mu)
        Q = np.eye(d) - self.P
        Xm = 1j * beta * Q * self.D[None, :]
        Ginv = np.eye(d) / (1.0 + mu) + beta * self.P
        G = (1.0 + mu) * np.eye(d) - mu * self.P
        lam, V = np.linalg.eig(Xm)
        Vinv = np.linalg.inv(V)
        err = np.linalg.norm((V * lam) @ Vinv - Xm) / max(1.0, np.linalg.norm(Xm))
        if err > 1e-7:
            # Xm has Jordan blocks for some chains, and then its eigenvectors can be too poor to use
            # (seen with some linear algebra libraries). The same integral is a block of one matrix
            # exponential, which needs no eigenvectors; it is slower.
            block = np.zeros((2 * d, 2 * d), complex)
            block[:d, :d] = Xm
            block[:d, d:] = Ginv
            block[d:, d:] = np.diag(1j * self.D)
            return lambda T: expm(block * T)[:d, d:] @ G
        Yt = Vinv @ Ginv
        z = 1j * self.D
        diff = lam[:, None] - z[None, :]
        same = np.abs(diff) < 1e-9

        def M_G(T):
            num = np.exp(lam * T)[:, None] - np.exp(z * T)[None, :]
            ker = np.where(same, T * np.exp(z * T)[None, :], num / np.where(same, 1, diff))
            return V @ (Yt * ker) @ G

        return M_G

    def smin(self, f, T):
        return np.linalg.svd(f(T), compute_uv=False)[-1] / T

    def first_conjugate(self, mu, Tmax, step=None, tol=1e-6):
        """First T in (0, Tmax] with M(T) singular, or None.

        A conjugate point is a V-shaped zero of the smallest singular value, so every
        local minimum on a fine grid is refined and accepted only if it goes to zero.
        """
        f = self.jacobi(mu)
        lb = 2 * np.pi / self.bandwidth
        step = step or lb / 240      # conjugate times can come in close pairs
        Ts = [0.97 * lb, 0.97 * lb + step]
        vals = [self.smin(f, Ts[0]), self.smin(f, Ts[1])]
        g = (np.sqrt(5) - 1) / 2
        while Ts[-1] < Tmax:
            Ts.append(Ts[-1] + step)
            vals.append(self.smin(f, Ts[-1]))
            if vals[-2] <= vals[-3] and vals[-2] <= vals[-1]:
                a, b = Ts[-3], Ts[-1]
                c, e = b - g * (b - a), a + g * (b - a)
                fc, fe = self.smin(f, c), self.smin(f, e)
                for _ in range(40):
                    if fc < fe:
                        b, e, fe = e, c, fc
                        c = b - g * (b - a)
                        fc = self.smin(f, c)
                    else:
                        a, c, fc = c, e, fe
                        e = a + g * (b - a)
                        fe = self.smin(f, e)
                if min(fc, fe) < tol:
                    return 0.5 * (a + b)
        return None

    def eigen_bounds(self, mu):
        """min over eigen-operators |m><n| of 2 pi g / omega (upper bound on T*)."""
        loc = np.real(np.einsum("ij,ij->i", self.B, self.B.conj()))   # local weight
        g = 1.0 + mu * (1.0 - loc)
        m = self.D > 1e-9
        return float(np.min(2 * np.pi * g[m] / self.D[m]))
