"""Finite-size test of the reduction: I_mu > 0 iff the kernel operator E is below 1/mu.

The first conjugate time found from E (midpoint rule) is compared with the value of the Jacobi
equation stored in scale_n3.jsonl for the same Hamiltonian and easy space.
"""
import json
import numpy as np
from scipy.linalg import eigh
from geom import Geometry, gue, local_strings


def top(geo, T, mu, M):
    h = T / M
    tau = h * np.arange(-(M - 1), M)
    D, B = geo.D, geo.B
    zero = np.abs(D) < 1e-9
    lam, nup = D / (1 + mu), D * mu / (1 + mu)
    cot = np.where(zero, 0.0, 1 / np.tan(np.where(zero, 1.0, lam * T / 2)))
    blocks = []
    for t in tau:
        f = (lam / 2) * np.exp(-1j * nup * t) * (1j * np.sign(np.round(t / h)) - cot)
        f[zero] = -1.0 / T
        blocks.append(h * (B.conj().T * f) @ B)
    blocks = np.array(blocks)
    d = B.shape[1]
    idx = np.arange(M)[:, None] - np.arange(M)[None, :] + M - 1
    E = blocks[idx].transpose(0, 2, 1, 3).reshape(M * d, M * d)
    return float(eigh(E, eigvals_only=True, subset_by_index=[M * d - 1, M * d - 1])[0])


def first_time(geo, mu, M, lo, hi):
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mu * top(geo, mid, mu, M) > 1 else (mid, hi)
    return (lo + hi) / 2


if __name__ == "__main__":
    ref = {r["mu"]: r["T"] for r in map(json.loads, open("scale_n3.jsonl")) if r["case"] == "gue1"}
    geo = Geometry(gue(3, 1), local_strings(3, 1))
    for mu in (1.0, 4.0, 16.0):
        for M in (80, 160):
            T = first_time(geo, mu, M, 0.8 * ref[mu], min(1.2 * ref[mu], 0.999 * 2 * np.pi * (1 + mu) / geo.bandwidth))
            print(json.dumps(dict(mu=mu, M=M, T_reduction=T, T_jacobi=ref[mu], dim=int(geo.B.shape[1]))), flush=True)
