"""Exponents of the first conjugate time against those of the penalty (GUE, large n)."""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = pathlib.Path(__file__).resolve().parent.parent / "paper" / "figs"
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.fill_between([0, 2, 3.4], [0, 2, 2], 2.8, color="#f3d9d4", linewidth=0)
ax.plot([0, 1], [0, 1], color="#1f4e79", linewidth=3.2, solid_capstyle="butt")
ax.plot([1, 2, 3.4], [1, 2, 2], color="#1f4e79", linewidth=1.6, linestyle=(0, (5, 2)))
# each grid line stops short of the label it would otherwise cross
for x, low, high in ((1, 0.0, 0.24), (1, 0.62, 2.1), (2, 0.0, 1.11), (2, 1.50, 2.1)):
    ax.plot([x, x], [low, high], color="#999999", linewidth=0.7, linestyle=":")
ax.axhline(1, color="#999999", linewidth=0.7, linestyle=":")
ax.text(0.62, 0.30, "$T_*=(\\pi/2+o(1))(1+\\mu)$\n(Theorem 6.5)", fontsize=9)
ax.text(1.52, 1.18, "$T_*$ of order $\\mu$,\nup to powers of $n$", fontsize=9)
ax.text(2.35, 1.72, "$T_*$ of order $4^n$,\nup to powers of $n$", fontsize=9)
ax.text(0.25, 2.25, "a conjugate point has occurred:\nshorter paths exist nearby", fontsize=9, color="#7a2e22")
ax.text(3.38, 1.04, "Heisenberg time $2^n$", fontsize=8, color="#666666", ha="right")
ax.set_xlim(0, 3.4)
ax.set_ylim(0, 2.8)
ax.set_xticks([0, 1, 2, 3], ["$1$", "$2^n$", "$4^n$", "$8^n$"])
ax.set_yticks([0, 1, 2], ["$1$", "$2^n$", "$4^n$"])
ax.set_xlabel("penalty $\\mu$")
ax.set_ylabel("first conjugate time $T_*$")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(out / "f06_phase.pdf")
print("ok")
