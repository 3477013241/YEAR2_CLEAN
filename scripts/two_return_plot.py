# from src import AnalysisState, PlotManager
#
# state1 = AnalysisState.load(
#     r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output\KIC_009414905\AnalysisState\analysis_state_KIC_009414905_return_1.joblib"
# )
#
# state2 = AnalysisState.load(
#     r"CC:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output\KIC_009414905\AnalysisState\analysis_state_KIC_009414905_return_2.joblib"
# )
#


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src import AnalysisState

kic = "009414905"
base = Path(r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output") / f"KIC_{kic}"
states = [AnalysisState.load(base / "AnalysisState" / f"analysis_state_KIC_{kic}_return_{i}.joblib") for i in (1, 2)]
colors = ["#2166AC", "#B2182B"]

fig, axes = plt.subplots(3, 2, figsize=(9, 9),
                         gridspec_kw={"height_ratios": [1.5, 1, 1]},
                         layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)

for j, (s, color) in enumerate(zip(states, colors)):
    # Row 1: Return map + fixed points
    ax, ax2 = axes[0, j], axes[0, j].twinx()
    x, y = np.asarray(s.x_n), np.asarray(s.x_next)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.scatter(x, y, s=4, c="gray", alpha=0.35, rasterized=True)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)

    for r in s.fixed_results:
        xs, sigma = r["x_star"], r["std_lambda"]
        eig = np.max(np.abs(r["eigvals"]))
        c = "green" if eig + 2*sigma < 1 else "red" if eig - 2*sigma > 1 else "yellow"
        yr = y[np.argmin(np.abs(x - xs))]
        ax.scatter(xs, yr, s=45, c=c, edgecolor="black", lw=0.5, zorder=4)
        ax.plot([xs, xs], [xs, yr], "k:", lw=0.7, alpha=0.5)
        ax2.errorbar(xs, eig, yerr=sigma, fmt="ko", ms=2.5, capsize=2, elinewidth=0.65)

    ax.set(xlabel=r"$x_n$", ylabel=rf"$x_{{n+{s.return_number}}}$",
           xlim=(lo, hi), ylim=(lo, hi), title=f"Return number = {s.return_number}")
    ax.set_box_aspect(1)
    ax2.set_ylabel("Maximum eigenvalue with uncertainty", fontsize=8)

    # Row 2: Transverse FTLE series
    ftle = np.asarray(s.qr_trans, dtype=float)
    ftle = ftle[np.isfinite(ftle)]
    ax = axes[1, j]
    ax.plot(ftle, "o", color=color, ms=2.5, lw=0.8)
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.set(xlabel="Index (group start)", ylabel="Transverse FTLE")

    # Row 3: FTLE distribution
    ax = axes[2, j]
    ax.hist(ftle, bins=30, color=color, alpha=0.8)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set(xlabel="Transverse FTLE", ylabel="Count")

for i, ax in enumerate(axes.flat):
    ax.text(0.02, 0.98, f"({chr(97+i)})", transform=ax.transAxes,
            ha="left", va="top", fontweight="bold", fontsize=10)
    ax.tick_params(direction="in", labelsize=8)
    ax.grid(alpha=0.15)

out = base / "Comparison"
out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"KIC_{kic}_return_1_vs_2.{ext}", dpi=600, bbox_inches="tight")

plt.show()
