import matplotlib.pyplot as plt


def plot_surrogate_test(
    test_res,
    kic_id=None,
    bins=30,
    figsize=(12, 4),
    alpha=0.7,
):
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # ============================================================
    # NPE
    # ============================================================
    axes[0].hist(
        test_res["surrogate_values"],
        bins=bins,
        alpha=alpha,
        label="Surrogates",
    )

    axes[0].axvline(
        test_res["E_data"],
        color="red",
        linewidth=3,
        label="Original data",
    )

    axes[0].set_xlabel("Nonlinear prediction error")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Nonlinear prediction error")
    axes[0].legend()

    # ============================================================
    # Lempel-Ziv complexity
    # ============================================================
    axes[1].hist(
        test_res["lzc_surrogate_values"],
        bins=bins,
        alpha=alpha,
        label="Surrogates",
    )

    axes[1].axvline(
        test_res["lzc_data"],
        color="red",
        linewidth=3,
        label="Original data",
    )

    axes[1].set_xlabel("Lempel-Ziv complexity")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Lempel-Ziv complexity")
    axes[1].legend()

    # ============================================================
    # Overall title
    # ============================================================
    if kic_id is not None:
        fig.suptitle(f"{kic_id}: Surrogate Test for Nonlinearity")

    fig.tight_layout()

    return fig, axes

def plot_surrogate_from_state(state, plotter):
    fig, ax = plot_surrogate_test(
        state.test_res,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    plotter.finish(
        fig,
        key="surrogate",
        state=state,
    )

    return fig, ax