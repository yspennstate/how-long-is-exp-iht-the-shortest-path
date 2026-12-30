"""All 25 figures of the paper. Usage: python figures.py 1 2 3 ...  (small systems only)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.sparse as sp
from geom import Geometry, ising, gue, local_strings, pauli
from corr import chain, sector_ops, site_op, Spectral, lowest_eigenvalue

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.figsize": (6.0, 3.4), "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight"})
BLUE, RED, GREEN, GREY = "#2a5db0", "#c0392b", "#2e8b57", "#777777"
COL = {"gue": BLUE, "chaotic": RED, "integrable": GREEN}
LAB = {"gue": "GUE", "chaotic": "mixed-field chain", "integrable": "transverse-field chain"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("wrote", name, flush=True)


def jl(path):
    p = os.path.join(os.path.dirname(__file__), path)
    return [json.loads(l) for l in open(p) if l.startswith("{")] if os.path.exists(p) else []


def f01():
    fig = plt.figure(figsize=(4.6, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 24))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#cccccc", lw=0.5)
    t = np.linspace(0, 1.3 * np.pi, 300)
    g = np.array([np.sin(t), 0 * t, np.cos(t)])
    ax.plot(*g[:, t <= np.pi], color=BLUE, lw=2.5, label="shortest up to the antipode")
    ax.plot(*g[:, t >= np.pi], color=RED, lw=2.5, label="no longer shortest")
    end = g[:, -1]
    s = np.linspace(0, 1, 100)
    start = np.array([0, 0, 1.0])
    ang = np.arccos(start @ end)
    short = (np.sin((1 - s) * ang)[None] * start[:, None] + np.sin(s * ang)[None] * end[:, None]) / np.sin(ang)
    ax.plot(*short, color=GREEN, lw=2, ls="--", label="shorter path to the same point")
    ax.scatter(0, 0, 1, color="k"); ax.scatter(0, 0, -1, color="k")
    ax.text(0.08, 0, 1.12, "start"); ax.text(0.08, 0, -1.3, "first conjugate point")
    ax.set_axis_off(); ax.view_init(18, -72); ax.legend(loc="upper left", fontsize=8)
    ax.set_box_aspect((1, 1, 1))
    save(fig, "f01_sphere")


def f02():
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 3.6), sharex=True)
    s = np.linspace(0, 1, 400)
    ax[0].plot(s, np.ones_like(s), color=BLUE, lw=2)
    ax[0].fill_between(s, 1, 1 + 0.35 * np.sin(4 * np.pi * s) * np.sin(np.pi * s), color=RED, alpha=0.4)
    ax[0].set_ylabel("drive"); ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["0", "$H$"]); ax[0].set_ylim(0, 1.6)
    ax[0].text(0.02, 0.3, "$H + \\varepsilon K(s)$")
    ph = 0.6 * np.sin(np.pi * s) ** 2
    ax[1].plot(s, ph, color=RED, lw=2); ax[1].plot(s, 0 * s, color=BLUE, lw=2)
    ax[1].set_ylabel("$\\Phi(s)$"); ax[1].set_xlabel("$s/T$")
    ax[1].text(0.34, 0.66, "deviation in the frame of $H$ returns to zero", fontsize=9)
    ax[1].set_ylim(-0.1, 0.85)
    save(fig, "f02_variation")


def f03():
    fig, ax = plt.subplots()
    w = 2.0
    for lo, hi in ((-6, -w - 0.02), (-w + 0.02, 4)):
        x = np.linspace(lo, hi, 800)
        ax.plot(x, x / (x + w), color=BLUE)
    ax.axvspan(-w, 0, color=RED, alpha=0.15); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-4, 5); ax.set_xlabel("$\\xi$  (frequency of the perturbation)")
    ax.set_ylabel("$\\xi/(\\xi+\\omega)$,  $\\omega=2$"); ax.text(-1.85, 3.2, "lowers\nthe energy", color=RED)
    save(fig, "f03_symbol")


def f04():
    fig, ax = plt.subplots()
    n = 3
    for k, c in ((1, BLUE), (2, RED)):
        geo = Geometry(ising(n, 0, 1.0, J=0.0), local_strings(n, k))
        f = geo.jacobi(16.0)
        Ts = np.linspace(0.15, 4.2, 420)
        ax.semilogy(Ts, [geo.smin(f, T) + 1e-16 for T in Ts], color=c, label=f"easy: weight $\\leq{k}$")
        ax.axvline(np.pi / k, color=c, ls=":", lw=1)
    ax.set_ylim(1e-4, 2); ax.set_xlabel("$T$"); ax.set_ylabel("smallest singular value of $M(T)G/T$"); ax.legend()
    save(fig, "f04_free")


def f05():
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0))
    t = np.linspace(0, 2 * np.pi, 200)
    z = np.exp(1j * t) - 1
    ax[0].fill(z.real, z.imag, color=BLUE, alpha=0.2); ax[0].plot(z.real, z.imag, color=BLUE)
    ax[0].plot(0, 0, "ko"); ax[0].set_aspect("equal"); ax[0].set_title("$\\Phi(s)/a=e^{2\\pi is/T}-1$", fontsize=10)
    T = np.linspace(0.4, 6, 300); lam = 2 * np.pi / T
    ax[1].plot(T, lam * T * (lam - 2.0), color=BLUE); ax[1].axhline(0, color="k", lw=0.6)
    ax[1].axvline(np.pi, color=RED, ls=":"); ax[1].set_xlabel("$T$"); ax[1].set_ylabel("$I=\\lambda T(\\lambda-\\omega)$, $\\omega=2$")
    ax[1].set_ylim(-14, 30)
    fig.tight_layout()
    save(fig, "f05_isoperimetry")


def f06():
    fig, ax = plt.subplots()
    x = np.linspace(1e-3, 4, 4000)
    ax.plot(x, x / 2 * np.log(np.abs((x + 1) / (x - 1 + 1e-12))), color=BLUE, label="$\\frac{x}{2}\\log|\\frac{x+1}{x-1}|$")
    ax.plot(x, np.minimum(1, x ** 2), color=RED, ls="--", label="$\\min(1,x^2)$")
    ax.set_ylim(0, 3); ax.set_xlabel("$x=\\xi/a$"); ax.legend()
    save(fig, "f06_kernel")


def hilbert_M(rho, w, xi):
    """xi * p.v. int rho(w)/(xi - w) dw on a symmetric grid, midpoint offsets avoid the pole."""
    h = w[1] - w[0]
    out = []
    for x in xi:
        k = np.round(x / h)
        y = k * h
        d = y - (w + h / 2)
        out.append(y * np.sum(np.interp(w + h / 2, w, rho) / d) * h)
    return np.array(out)


def f07():
    fig, ax = plt.subplots()
    w = np.arange(-60, 60, 0.004)
    xi = np.linspace(0.02, 4, 200)
    dens = {"Lorentzian": 1 / np.pi / (1 + w ** 2), "Gaussian": np.exp(-w ** 2 / 2) / np.sqrt(2 * np.pi),
            "semicircle": 2 / np.pi * np.sqrt(np.clip(1 - w ** 2, 0, None)),
            "hyperbolic secant": 0.5 / np.cosh(np.pi * w / 2)}
    for name, rho in dens.items():
        ax.plot(xi, hilbert_M(rho, w, xi), label=name)
    for lo, hi in ((0.02, 0.985), (1.015, 4)):
        x = np.linspace(lo, hi, 300)
        ax.plot(x, x ** 2 / (x ** 2 - 1), color="k", ls="--", label="two sharp lines" if lo < 0.5 else None)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-3, 3.5); ax.set_xlabel("$\\xi$"); ax.set_ylabel("$M(\\xi)$"); ax.legend(ncol=2, fontsize=8)
    save(fig, "f07_symbols")


def chain_spec(n, hx, hz):
    H = chain(n, hx, hz)
    ops = sector_ops(n, 1, n // 2)          # X, Y, Z at momentum pi
    return Spectral(H, ops)


def f08_09():
    specs = {"integrable": chain_spec(8, 1.0, 0.0), "chaotic": chain_spec(8, 0.905, 0.809)}
    taus = np.linspace(0, 15, 600)
    fig, ax = plt.subplots()
    for name, sp in specs.items():
        ax.plot(taus, sp.C(taus)[:, 2, 2].real, color=COL[name], label=LAB[name])
    ax.set_xlabel("$\\tau$"); ax.set_ylabel("$\\langle a, e^{iD\\tau}a\\rangle$,  $a$: $Z$ at momentum $\\pi$"); ax.legend()
    save(fig, "f08_autocorr")
    fig, ax = plt.subplots(2, 1, figsize=(6, 3.8), sharex=True)
    for k, (name, sp) in enumerate(specs.items()):
        hist, edges = np.histogram(sp.w, bins=240, range=(-6, 6), weights=sp.W[2, 2].real)
        ax[k].bar(edges[:-1], hist, width=np.diff(edges), color=COL[name], align="edge")
        ax[k].set_ylabel(name)
    ax[1].set_xlabel("$\\omega$")
    save(fig, "f09_spectra")


def haar(N, rng):
    q, r = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def auto(V, E, A, taus):
    At = V.conj().T @ A @ V
    W = np.abs(At) ** 2 / len(E)
    D = E[:, None] - E[None, :]
    return np.array([np.sum(W * np.cos(D * t)) for t in taus])


def f10_11():
    rng = np.random.default_rng(5)
    taus = np.linspace(0, 8, 160)
    n = 5; N = 2 ** n
    E = np.linalg.eigvalsh(gue(n, 3) * 2)
    A = site_op(n, {0: "X"})
    mean = np.mean([auto(haar(N, rng), E, A, taus) for _ in range(120)], axis=0)
    c = (np.abs(np.exp(-1j * np.outer(taus, E)).sum(1)) ** 2 - 1) / (N ** 2 - 1)
    fig, ax = plt.subplots()
    ax.plot(taus, c, color=BLUE, label="$(|\\mathrm{tr}\\,e^{-iH\\tau}|^2-1)/(N^2-1)$")
    ax.plot(taus[::4], mean[::4], "o", color=RED, ms=3.5, label="average over 120 eigenbases")
    ax.set_xlabel("$\\tau$"); ax.legend()
    save(fig, "f10_sff")
    Ns, dev = [], []
    for n in range(3, 10):
        N = 2 ** n
        E = 2 * np.cos(np.pi * (np.arange(N) + 0.5) / N)
        A = site_op(n, {0: "X"}).real
        c1 = (np.abs(np.exp(-1.5j * E).sum()) ** 2 - 1) / (N ** 2 - 1)
        vals = [auto(haar(N, rng), E, A, [1.5])[0] for _ in range(60 if n < 8 else 24)]
        Ns.append(N); dev.append(np.sqrt(np.mean((np.array(vals) - c1) ** 2)))
    fig, ax = plt.subplots()
    ax.loglog(Ns, dev, "o", color=BLUE, label="root mean square deviation at $\\tau=1.5$")
    ax.loglog(Ns, dev[0] * Ns[0] / np.array(Ns), color=GREY, ls="--", label="slope $-1$")
    ax.set_xlabel("$N=2^n$"); ax.legend()
    save(fig, "f11_concentration")


def f12():
    geo = Geometry(gue(3, 1), local_strings(3, 1))
    fig, ax = plt.subplots()
    Ts = np.linspace(2.0, 22, 900)
    for mu, c in ((1.0, BLUE), (4.0, GREEN), (16.0, RED)):
        f = geo.jacobi(mu)
        ax.semilogy(Ts, [geo.smin(f, T) + 1e-16 for T in Ts], color=c, lw=1, label=f"$\\mu={mu:g}$")
    ax.set_ylim(1e-5, 2); ax.set_xlabel("$T$"); ax.set_ylabel("smallest singular value of $M(T)G/T$"); ax.legend()
    save(fig, "f12_sigma_gue")


def f13_14():
    rows = [r for r in jl("scale_n3.jsonl") if r["case"] in ("gue1", "chaotic", "integrable")]
    fig, ax = plt.subplots()
    fig2, ax2 = plt.subplots(1, 3, figsize=(6.6, 2.7), sharex=True)
    for k, case in enumerate(("gue1", "chaotic", "integrable")):
        key = case.rstrip("1")
        r = [x for x in rows if x["case"] == case and x["mu"] > 0]
        mu = [x["mu"] for x in r]
        ax.semilogx(mu, [x["T"] for x in r], "o-", color=COL[key], label=LAB[key])
        ax2[k].loglog(mu, [x["T"] for x in r], "o-", color=COL[key], label="$T_*$")
        ax2[k].loglog(mu, [x["lower"] for x in r], color=GREY, ls="--", label="$2\\pi/\\Lambda$")
        ax2[k].loglog(mu, [x["upper"] for x in r], color="k", ls=":", label="upper bound")
        ax2[k].set_title(LAB[key], fontsize=9); ax2[k].set_xlabel("$\\mu$")
    ax.set_xlabel("penalty $\\mu$"); ax.set_ylabel("$T_*(\\mu)$"); ax.legend()
    ax2[0].legend(fontsize=8)
    save(fig, "f13_tstar_n3")
    fig2.tight_layout()
    save(fig2, "f14_bounds")


def f15():
    rows = jl("exact_n4.jsonl") + jl("exact_n4b.jsonl")
    fig, ax = plt.subplots()
    for case in ("gue1", "chaotic", "integrable"):
        key = case.rstrip("1")
        r = sorted([x for x in rows if x["case"] == case and x["T"]], key=lambda x: x["mu"])
        if r:
            ax.semilogx([x["mu"] for x in r], [x["T"] for x in r], "o-", color=COL[key], label=LAB[key])
    ax.set_xlabel("penalty $\\mu$"); ax.set_ylabel("$T_*(\\mu)$, four qubits"); ax.legend()
    save(fig, "f15_tstar_n4")


def f16_17():
    n = 5
    cases = {"gue": (gue(n, 1), local_strings(n, 1)),
             "chaotic": (ising(n, 0.905, 0.809), local_strings(n, 2, geometric=True)),
             "integrable": (ising(n, 1.0, 0.0), local_strings(n, 2, geometric=True))}
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)
    fig2, ax2 = plt.subplots()
    for k, (name, (H, strings)) in enumerate(cases.items()):
        geo = Geometry(H, strings)
        loc = np.real(np.einsum("ij,ij->i", geo.B, geo.B.conj()))
        m = geo.D > 1e-9
        ax[k].plot(geo.D[m], loc[m], ".", ms=2, color=COL[name])
        ax[k].set_title(LAB[name], fontsize=9); ax[k].set_xlabel("$\\omega$")
        ax2.hist(loc[m], bins=40, range=(0, 1), histtype="step", color=COL[name], label=LAB[name], lw=1.5)
    ax[0].set_ylabel("easy weight $\\|Pa\\|^2$")
    fig.tight_layout()
    save(fig, "f16_eigenops")
    ax2.set_yscale("log"); ax2.set_xlabel("easy weight of an eigen-operator"); ax2.set_ylabel("count"); ax2.legend()
    save(fig2, "f17_easyweight")


def gue_spec(n, seed, m=6):
    H = gue(n, seed) * 2.0
    N = 2 ** n
    ops = [H / np.sqrt(np.trace(H @ H).real / N)]
    for j in range(m):
        o = site_op(n, {j % n: "XYZ"[(j // n) % 3]})
        o = o - (np.trace(ops[0] @ o) / N) * ops[0]
        ops.append(o / np.sqrt(np.trace(o.conj().T @ o).real / N))
    return Spectral(H, ops)


def f18():
    fig, ax = plt.subplots()
    for n, Tmax in ((4, 10), (5, 20), (6, 48), (7, 64)):
        sp = gue_spec(n, 1)
        Ts = np.geomspace(1.0, Tmax, 18)
        vals = [lowest_eigenvalue(sp, T, max(24, int(np.ceil(3 * T)))) for T in Ts]
        ax.plot(Ts, vals, "o-", ms=3, label=f"$n={n}$")
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1e-3); ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("$T$"); ax.set_ylabel("smallest eigenvalue"); ax.legend()
    save(fig, "f18_lambda_min")


def f19():
    rows = jl("certified_gue.jsonl")
    fig, ax = plt.subplots()
    done = [r for r in rows if r["turned_negative"]]
    open_ = [r for r in rows if not r["turned_negative"]]
    ax.semilogy([r["n"] for r in done], [r["Tc"] for r in done], "o", color=BLUE, label="largest $T$ with $q_T>0$")
    ax.semilogy([r["n"] for r in open_], [r["Tc"] for r in open_], "^", color=BLUE, mfc="none", label="still positive at this $T$")
    n = np.array([4, 8])
    ax.semilogy(n, 4.4 * 2.0 ** ((n - 4) / 4), color=GREY, ls="--", label="slope of $2^{n/4}$")
    ax.set_xlabel("qubits $n$"); ax.set_ylabel("$T$"); ax.set_xticks(range(4, 9)); ax.legend()
    save(fig, "f19_certified")


def f20():
    rows = jl("certified_chain.jsonl")
    names = ["field only", "integrable TFI", "mixed field"]
    fig, ax = plt.subplots()
    for k, q in enumerate((0, 4)):
        vals = [next(r["Tc"] for r in rows if r["model"] == m and r["q"] == q) for m in names]
        ax.bar(np.arange(3) + 0.38 * k, vals, 0.36, label=f"momentum sector {q} of 8", color=(BLUE, RED)[k])
    ax.set_xticks(np.arange(3) + 0.19); ax.set_xticklabels(["field only", "transverse-field", "mixed-field"])
    ax.set_ylabel("largest $T$ with $q_T>0$"); ax.set_ylim(0, 1.0); ax.legend()
    save(fig, "f20_chains")


def jacobi_field(geo, mu, T, ss):
    f = geo.jacobi(mu)
    _, _, Vh = np.linalg.svd(f(T))
    v = Vh[-1].conj()
    G = (1 + mu) * np.eye(geo.D.size) - mu * geo.P
    Gi = np.eye(geo.D.size) / (1 + mu) + mu / (1 + mu) * geo.P
    m = G @ v
    K = []
    for s in ss:
        phi = f(s) @ v if s > 0 else 0 * v
        K.append(Gi @ (np.exp(1j * geo.D * s) * m - 1j * geo.D * phi))
    return np.array(K)


def f21():
    geo = Geometry(gue(3, 1), local_strings(3, 1))
    mu = 4.0
    T = geo.first_conjugate(mu, Tmax=12.0)
    ss = np.linspace(0, T, 160)
    K = jacobi_field(geo, mu, T, ss)
    KL = K @ geo.P.T
    fig, ax = plt.subplots()
    # jacobi_field solves in the reversed variable field -e^{isD} Phi(-s): read K backwards
    ax.plot(ss / T, np.linalg.norm(KL, axis=1)[::-1], color=BLUE, label="easy part $\\|PK(s)\\|$")
    ax.plot(ss / T, np.linalg.norm(K - KL, axis=1)[::-1], color=RED, label="hard part $\\|QK(s)\\|$")
    ax.set_xlabel(f"$s/T_*$   ($T_*={T:.3f}$, $\\mu=4$)"); ax.legend()
    save(fig, "f21_jacobi")


def index_matrix(geo, mu, T, modes, nq=400):
    """Index form on Phi = sum_k sin(pi k s/T) c_k, assembled by quadrature."""
    d = geo.D.size
    G = (1 + mu) * np.eye(d) - mu * geo.P
    s = (np.arange(nq) + 0.5) * T / nq
    k = np.arange(1, modes + 1)
    S = np.sin(np.pi * np.outer(k, s) / T)
    C = (np.pi * k / T)[:, None] * np.cos(np.pi * np.outer(k, s) / T)
    M = np.zeros((modes, d, modes, d), complex)
    wdiff = geo.D[:, None] - geo.D[None, :]          # phase of <e^{-iDs}x_i, G e^{-iDs}x_j>
    uniq = np.round(wdiff, 10)
    vals, inv = np.unique(uniq, return_inverse=True)
    ph = np.exp(1j * np.outer(vals, s))
    W = np.einsum("aq,bq,vq->vab", C, C, ph, optimize=True) * T / nq
    area = (S @ C.T) * T / nq
    for a in range(modes):
        for b in range(modes):
            block = G * W[inv.reshape(d, d), a, b]
            block[np.diag_indices(d)] += 1j * geo.D * area[a, b]
            M[a, :, b, :] = block
    M = M.reshape(modes * d, modes * d)
    return 0.5 * (M + M.conj().T)


def f22():
    geo = Geometry(gue(3, 1), local_strings(3, 1))
    mu, N = 4.0, 8
    Ts_star = geo.first_conjugate(mu, Tmax=12.0)
    E = geo.E
    Vh = np.linalg.eigh(gue(3, 1))[1]
    modes = 8
    fig, ax = plt.subplots()
    lows = []
    for fac, c in ((0.85, BLUE), (1.25, RED)):
        T = fac * Ts_star
        M = index_matrix(geo, mu, T, modes)
        w, U = np.linalg.eigh(M)
        lows.append(w[0])
        coeff = U[:, 0].reshape(modes, N, N)
        coeff = coeff + np.conj(np.transpose(coeff, (0, 2, 1)))
        if np.linalg.norm(coeff) < 1e-6:
            coeff = 1j * (U[:, 0].reshape(modes, N, N) - np.conj(np.transpose(U[:, 0].reshape(modes, N, N), (0, 2, 1))))
        coeff /= np.linalg.norm(coeff) / np.sqrt(N)
        ns = 600
        s = np.linspace(0, T, ns + 1)
        Phi = np.einsum("ks,kij->sij", np.sin(np.pi * np.outer(np.arange(1, modes + 1), s) / T), coeff)
        lam, W = np.linalg.eigh(Phi)

        def energy(eps):
            U_ = np.exp(-1j * E[None, :] * s[:, None])[:, :, None] * ((W * np.exp(-1j * eps * lam)[:, None, :]) @ np.conj(np.transpose(W, (0, 2, 1))))
            step = U_[1:] @ np.conj(np.transpose(U_[:-1], (0, 2, 1)))
            el, ev = np.linalg.eig(step)
            gen = (ev * (1j * np.log(el) / (T / ns))[:, None, :]) @ np.linalg.inv(ev)
            v = gen.reshape(ns, -1) / np.sqrt(N)
            norm2 = np.sum(np.abs(v) ** 2, axis=1)
            easy = np.sum(np.abs(v @ geo.B.conj()) ** 2, axis=1)
            return 0.5 * np.sum(norm2 + mu * (norm2 - easy)) * T / ns

        eps = np.linspace(-0.12, 0.12, 25)
        e0 = energy(0.0)
        ax.plot(eps, [energy(x) - e0 for x in eps], color=c, label=f"$T={fac}\\,T_*$")
    ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("$\\varepsilon$"); ax.set_ylabel("energy$(\\varepsilon)$ $-$ energy$(0)$"); ax.legend()
    print("lowest index eigenvalues below/above T*:", lows)
    save(fig, "f22_shortcut")


def f23():
    fig, ax = plt.subplots(figsize=(6.6, 1.7))
    boxes = ["random\nproduct state", "evolve under\n$H$ for time $\\tau$", "measure easy\nobservable $a$",
             "correlate with\ninitial $b$: $C_{ab}(\\tau)$", "matrix on $[0,T]$\npositive?"]
    for k, t in enumerate(boxes):
        ax.add_patch(plt.Rectangle((k * 1.3, 0), 1.05, 0.8, fc="#e8eef8", ec=BLUE))
        ax.text(k * 1.3 + 0.525, 0.4, t, ha="center", va="center", fontsize=8)
        if k:
            ax.annotate("", (k * 1.3, 0.4), (k * 1.3 - 0.25, 0.4), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.05, 6.35); ax.set_ylim(-0.05, 0.85); ax.set_axis_off()
    save(fig, "f23_protocol")


def shots_data(n=8, nstates=2000, reps=6, seed=1):
    """Estimate <b, e^{iD tau} a> for X,Y,Z at momentum pi from random product states."""
    rng = np.random.default_rng(seed)
    H = chain(n, 0.905, 0.809)
    E, V = np.linalg.eigh(H)
    ops = sector_ops(n, 1, n // 2)
    taus = np.linspace(0, 3.0, 31)
    Us = [(V * np.exp(-1j * E * t)) @ V.T for t in taus]
    out = []
    for r in range(reps):
        psi = np.ones((1, nstates), complex)
        for _ in range(n):
            u = rng.uniform(-1, 1, nstates); ph = rng.uniform(0, 2 * np.pi, nstates)
            q = np.array([np.sqrt((1 + u) / 2), np.exp(1j * ph) * np.sqrt((1 - u) / 2)])
            psi = (psi[:, None, :] * q[None, :, :]).reshape(-1, nstates)
        sops = [sp.csr_matrix(np.where(np.abs(O) > 1e-12, O, 0)) for O in ops]   # local operators are sparse
        r0 = np.array([np.sum(psi.conj() * (O @ psi), axis=0).real for O in sops])
        C = np.zeros((len(taus), 3, 3))
        for k, U in enumerate(Us):
            p = U @ psi
            for a, O in enumerate(sops):
                Op = O @ p
                mean = np.sum(p.conj() * Op, axis=0).real
                var = np.sum(np.abs(Op) ** 2, axis=0) - mean ** 2
                meas = mean + np.sqrt(np.clip(var, 0, None)) * rng.standard_normal(nstates)
                C[k, a, :] = 3 * (r0 @ meas) / nstates       # 3: the b's have weight one
        out.append(C)
        print("repetition", r, flush=True)
    exact = Spectral(H, ops).C(taus)
    return taus, np.array(out), exact


def form_from_samples(taus, C, T):
    h = taus[1] - taus[0]
    m = int(round(T / h))
    d = np.gradient(C[: m + 1], h, axis=0)
    d[0] = 0
    M = np.eye(3 * m, dtype=complex)
    for j in range(m):
        for l in range(j):
            block = 0.5 * h * d[j - l]
            M[3 * j:3 * j + 3, 3 * l:3 * l + 3] += block.T
            M[3 * l:3 * l + 3, 3 * j:3 * j + 3] += block.conj()
    return float(np.linalg.eigvalsh(M)[0])


def f24_25():
    cache = os.path.join(os.path.dirname(__file__), "shots_n8.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        taus, C, exact = z["taus"], z["C"], z["exact"]
    else:
        taus, C, exact = shots_data()
        np.savez(cache, taus=taus, C=C, exact=exact)
    fig, ax = plt.subplots()
    ax.plot(taus, exact[:, 2, 2].real, color="k", label="exact")
    ax.errorbar(taus, C[:, :, 2, 2].mean(0), C[:, :, 2, 2].std(0), fmt="o", ms=3, color=RED, label="2000 random states per time")
    ax.set_xlabel("$\\tau$"); ax.set_ylabel("correlation of $Z$ at momentum $\\pi$"); ax.legend()
    save(fig, "f24_shots")
    Ts = np.arange(0.4, 3.01, 0.2)
    ex = [form_from_samples(taus, exact.real, T) for T in Ts]
    sm = np.array([[form_from_samples(taus, C[r], T) for T in Ts] for r in range(C.shape[0])])
    fig, ax = plt.subplots()
    ax.plot(Ts, ex, color="k", label="from exact correlations")
    ax.errorbar(Ts, sm.mean(0), sm.std(0), fmt="o", ms=3, color=RED, label="from simulated data")
    ax.axhline(0, color=GREY, lw=0.8); ax.set_xlabel("$T$"); ax.set_ylabel("smallest eigenvalue"); ax.legend()
    save(fig, "f25_shots_certificate")


JOBS = {"1": f01, "2": f02, "3": f03, "4": f04, "5": f05, "6": f06, "7": f07, "8": f08_09, "10": f10_11,
        "12": f12, "13": f13_14, "15": f15, "16": f16_17, "18": f18, "19": f19, "20": f20, "21": f21,
        "22": f22, "23": f23, "24": f24_25}

if __name__ == "__main__":
    for a in sys.argv[1:]:
        try:
            JOBS[a]()
        except Exception as e:
            print("FAILED", a, type(e).__name__, e, flush=True)
