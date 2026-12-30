"""The limit of the first conjugate time as the penalty tends to infinity.

It should be the first T at which q_T stops being positive on the L-valued perturbations with
int_0^T C(r - s) K(r) dr = 0.  Midpoint rule; compared with the values at mu = 64 and 256 of the
Jacobi equation, extrapolated as T(inf) = (4 T(256) - T(64)) / 3.
"""
import json
import numpy as np
from scipy.linalg import eigh, svd
from geom import Geometry, gue, local_strings


def smallest(geo, T, M):
    h = T / M
    s = h * (np.arange(M) + 0.5)
    D, B = geo.D, geo.B
    d = B.shape[1]
    # one constraint block for each distinct frequency: int exp(i w r) Pi_w K(r) dr = 0
    keys = np.round(D, 9)
    rows = []
    for w in np.unique(keys):
        sel = keys == w
        _, sv, Vh = svd(B[sel], full_matrices=False)
        R = sv[sv > 1e-9][:, None] * Vh[sv > 1e-9]
        rows.append(np.kron(np.exp(1j * w * s), R) * np.sqrt(h))
    A = np.vstack(rows)
    _, sv, Vh = svd(A, full_matrices=True)
    Z = Vh[(sv > 1e-8 * sv[0]).sum():].conj().T
    # A(K, K) = (1/2) iint <K(s), -i sgn(s - r) D exp(-i D (s - r)) K(r)>
    blocks = []
    for lag in range(-(M - 1), M):
        f = -0.5j * np.sign(lag) * D * np.exp(-1j * D * lag * h)
        blocks.append(h * (B.conj().T * f) @ B)
    blocks = np.array(blocks)
    idx = np.arange(M)[:, None] - np.arange(M)[None, :] + M - 1
    Q = blocks[idx].transpose(0, 2, 1, 3).reshape(M * d, M * d) + np.eye(M * d)
    Qz = Z.conj().T @ Q @ Z
    return float(eigh(Qz, eigvals_only=True, subset_by_index=[0, 0])[0])


if __name__ == "__main__":
    data = [json.loads(line) for line in open("scale_n3.jsonl")]
    for case, seed in (("gue1", 1), ("gue2", 2)):
        ref = {r["mu"]: r["T"] for r in data if r["case"] == case}
        guess = (4 * ref[256.0] - ref[64.0]) / 3
        geo = Geometry(gue(3, seed), local_strings(3, 1))
        for M in (90, 135):
            lo, hi = 0.85 * guess, 1.15 * guess
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if smallest(geo, mid, M) < 0 else (mid, hi)
            print(json.dumps(dict(case=case, M=M, T_limit=(lo + hi) / 2, T_mu64=ref[64.0],
                                  T_mu256=ref[256.0], extrapolated=guess)), flush=True)
