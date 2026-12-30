"""J1-J2 Heisenberg chain in a field: the shortcut at pi/(2h) and the first conjugate time (bound pi/h)."""
import json
import sys
import numpy as np
from scipy.linalg import expm
from geom import Geometry, local_strings


class Defective(Geometry):
    """Same map K(0) -> Phi(T) by a block exponential, for spectra that make the generator defective."""

    def jacobi(self, mu):
        d, beta = self.D.size, mu / (1.0 + mu)
        Ginv = np.eye(d) / (1.0 + mu) + beta * self.P
        G = (1.0 + mu) * np.eye(d) - mu * self.P
        X = 1j * beta * (np.eye(d) - self.P) * self.D[None, :]
        block = np.block([[X, Ginv], [np.zeros((d, d)), np.diag(1j * self.D)]])
        return lambda T: expm(T * block)[:d, d:] @ G

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def site(n, ops):
    m = np.eye(1)
    for j in range(n):
        m = np.kron(m, ops.get(j, np.eye(2)))
    return m


def chain(n, h, J2=0.5):
    H = sum(h * site(n, {j: Z}) for j in range(n))
    for step, J in ((1, 1.0), (2, J2)):
        for j in range(n - step):
            H = H + J * sum(site(n, {j: P, j + step: P}) for P in (X, Y, Z))
    return H


if __name__ == "__main__":
    n, h = int(sys.argv[1]), 2.0                    # n for the conjugate times; shortcut uses n = 4, 6

    for m in (4, 6):                                # even n, so that S = sum Z / 2 has integer spectrum
        H, S = chain(m, h), sum(site(m, {j: Z}) for j in range(m)) / 2
        t = 1.3 * np.pi / (2 * h)                   # past the shortcut time
        H1 = H - 2 * np.pi * S / t

        def U(A):
            w, v = np.linalg.eigh(A)
            return (v * np.exp(-1j * t * w)) @ v.conj().T

        print(json.dumps(dict(n=m, endpoints_differ=float(np.abs(U(H) - U(H1)).max()),
                              length_direct=float(t * np.linalg.norm(H) / 2 ** (m / 2)),
                              length_shortcut=float(t * np.linalg.norm(H1) / 2 ** (m / 2)))), flush=True)
    H = chain(n, h)
    geo = Defective(H, local_strings(n, 2))
    lb = 2 * np.pi / geo.bandwidth
    for mu in (4.0, 16.0, 64.0):
        T = geo.first_conjugate(mu, Tmax=1.05 * np.pi / h, step=lb / 30)
        print(json.dumps(dict(n=n, h=h, mu=mu, T=T, lower=lb, bound=np.pi / h)), flush=True)
