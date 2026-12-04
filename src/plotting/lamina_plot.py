import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

def plot_laminar_lengths_linear(
    laminar_lengths,
    kic_id=None,
    figsize=(7, 4),
    alpha=0.7,
):
    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        laminar_lengths,
        bins=np.arange(1, laminar_lengths.max() + 1),
        density=True,
        alpha=alpha,
    )

    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax.set_xlabel("Laminar segment length")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{title_prefix}Laminar Length Distribution (Linear Scale)")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig, ax


def plot_laminar_powerlaw_fit(
    laminar_lengths,
    kic_id=None,
    figsize=(7, 4),
    debug=True,
):
    laminar_lengths = np.asarray(laminar_lengths)

    counts, bin_edges = np.histogram(
        laminar_lengths,
        bins="auto",
        density=True
    )

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    valid = counts > 0

    if np.sum(valid) < 3:
        print("⚠️ DEBUG: Power-law fit skipped (too few nonzero bins)")
        return None, None, {}

    log_bins = np.log10(bin_centers[valid])
    log_counts = np.log10(counts[valid])

    if debug:
        print("\n=== DEBUG: Power-law fitting diagnostics ===")
        print(f"Total histogram bins      : {len(bin_centers)}")
        print(f"Nonzero PDF bins          : {np.sum(valid)}")
        print(f"Var(log_bins)             : {np.var(log_bins):.3e}")
        print(f"Var(log_counts)           : {np.var(log_counts):.3e}")

    if np.var(log_bins) < 1e-8:
        print("⚠️ DEBUG: Power-law fit skipped (degenerate log bins)")
        return None, None, {}

    slope, intercept, r_value, _, _ = linregress(log_bins, log_counts)

    alpha = -slope
    r2 = r_value ** 2

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        bin_centers[valid],
        counts[valid],
        s=30,
        alpha=0.7,
        label="Data",
    )

    ax.plot(
        bin_centers[valid],
        10 ** (intercept + slope * log_bins),
        "r--",
        lw=2,
        label=rf"Fit: $\alpha={alpha:.2f}$",
    )

    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Laminar segment length")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{title_prefix}Laminar Length Distribution (Log--Log)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fit_result = {
        "alpha": alpha,
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "n_bins": int(np.sum(valid)),
        "counts": counts,
        "bin_centers": bin_centers,
        "valid": valid,
    }

    return fig, ax, fit_result

def plot_laminar_linear_from_state(state, plotter):
    fig, ax = plot_laminar_lengths_linear(
        state.laminar_lengths,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    plotter.finish(
        fig,
        key="laminar_linear",
        state=state,
    )

    return fig, ax

def plot_laminar_powerlaw_from_state(state, plotter):
    fig, ax, fit_result = plot_laminar_powerlaw_fit(
        state.laminar_lengths,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    if fit_result is not None:
        state.fit_result.update(fit_result)

    if fig is not None:
        plotter.finish(
            fig,
            key="laminar_powerlaw",
            state=state,
        )

    return fig, ax, fit_result




def plot_laminar_ccdf(
    laminar_lengths,
    kic_id=None,
    figsize=(6, 4),
):
    laminar_lengths = np.asarray(laminar_lengths)

    # ============================
    # Empirical CCDF
    # ============================
    unique_lengths = np.sort(np.unique(laminar_lengths))

    ccdf = np.array([
        np.sum(laminar_lengths >= L)
        for L in unique_lengths
    ]) / len(laminar_lengths)

    # ============================
    # Power-law fit in log-log
    # ============================
    log_x = np.log10(unique_lengths)
    log_y = np.log10(ccdf)

    slope, intercept, r_value, _, _ = linregress(log_x, log_y)

    # PDF exponent
    alpha = 1 - slope

    # ============================
    # Plot
    # ============================
    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        unique_lengths,
        ccdf,
        s=35,
        label="Empirical CCDF",
    )

    ax.plot(
        unique_lengths,
        10 ** (intercept + slope * log_x),
        "r--",
        lw=2,
        label=rf"Fit: $\alpha={alpha:.2f}$",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Laminar segment length")
    ax.set_ylabel(r"$P(L\geq l)$")

    title = "Laminar Length CCDF"
    if kic_id is not None:
        title = f"{kic_id}: {title}"

    ax.set_title(title)

    ax.grid(True, which="both", alpha=0.3)

    ax.legend()

    plt.tight_layout()

    fit_result = {
        "alpha": alpha,
        "slope": slope,
        "intercept": intercept,
        "r2": r_value**2,
    }

    return fig, ax, fit_result





def plot_bootstrap_threshold_comparison(
    alphas_main,
    parameter_main,
    alphas_sub=None,
    parameter_sub=None,
    kic_id=None,
    figsize=(6, 4),
):
    """
    Plot bootstrap distributions of the fitted power-law exponent
    for one or two laminar thresholds.

    Parameters
    ----------
    alphas_main : array-like
        Bootstrap exponents for the main threshold.
    parameter_main : float
        Main threshold factor (e.g. 0.25).

    alphas_sub : array-like, optional
        Bootstrap exponents for the secondary threshold.
    parameter_sub : float, optional
        Secondary threshold factor.

    kic_id : str, optional
        Target name for figure title.

    figsize : tuple
        Figure size.

    Returns
    -------
    fig, ax
    """

    fig, ax = plt.subplots(figsize=figsize)

    # ----------------------------
    # Secondary threshold
    # ----------------------------
    if alphas_sub is not None:

        ax.hist(
            alphas_sub,
            bins=30,
            alpha=0.45,
            edgecolor="black",
            label=(
                rf"$\delta={parameter_sub:.2f}\sigma_\Delta$, "
                rf"$\bar{{\alpha}}={np.mean(alphas_sub):.2f}$"
            ),
        )

        ax.axvline(
            np.mean(alphas_sub),
            linestyle="--",
            linewidth=2,
        )

    # ----------------------------
    # Main threshold
    # ----------------------------
    ax.hist(
        alphas_main,
        bins=30,
        alpha=0.45,
        edgecolor="black",
        label=(
            rf"$\delta={parameter_main:.2f}\sigma_\Delta$, "
            rf"$\bar{{\alpha}}={np.mean(alphas_main):.2f}$"
        ),
    )

    ax.axvline(
        np.mean(alphas_main),
        linestyle="--",
        linewidth=2,
    )

    # ----------------------------
    # Theoretical exponent
    # ----------------------------
    ax.axvline(
        1.5,
        linestyle=":",
        linewidth=2,
        label=r"Theoretical $\alpha=3/2$",
    )

    ax.set_xlabel(r"Bootstrap fitted exponent $\alpha$")
    ax.set_ylabel("Count")

    if kic_id is not None:
        ax.set_title(
            f"{kic_id}: Bootstrap distribution of fitted exponent"
        )

    ax.legend()
    fig.tight_layout()

    return fig, ax