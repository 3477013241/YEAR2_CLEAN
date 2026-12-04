import matplotlib.pyplot as plt


def plot_ftle_series(
    qr_trans,
    kic_id=None,
    figsize=(10, 5),
    marker="o",
    linestyle="-",
    linewidth=1.5,
    markersize=5,
):
    """
    Plot the transverse FTLE series.

    Parameters
    ----------
    qr_trans : array-like
        Transverse FTLE values.
    figsize : tuple, optional
        Figure size.
    marker : str, optional
        Marker style.
    linestyle : str, optional
        Line style.
    linewidth : float, optional
        Line width.
    markersize : float, optional
        Marker size.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        qr_trans,
        linestyle=linestyle,
        marker=marker,
        linewidth=linewidth,
        markersize=markersize,
        label="FTLE (transverse)",
    )

    ax.set_xlabel("Index (group start)")
    ax.set_ylabel("Lyapunov exponent")
    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax.set_title(
        f"{title_prefix}Transverse FTLE of Fixed Points via QR Decomposition"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax

def plot_ftle_from_state(state, plotter):
    fig, ax = plot_ftle_series(
        state.qr_trans,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    plotter.finish(
        fig,
        key="ftle",
        state=state,
    )

    return fig, ax

import matplotlib.pyplot as plt


def plot_ftle_pdf(
    qr_trans,
    kic_id=None,
    return_number=1,
    bins=30,
    figsize=(7, 5),
):
    """
    Plot the probability density (histogram) of transverse FTLE.

    Parameters
    ----------
    qr_trans : array-like
        Transverse FTLE values.
    kic_id : str, optional
        KIC identifier for the title.
    return_number : int
        Return number used in the analysis.
    bins : int
        Number of histogram bins.
    figsize : tuple
        Figure size.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        qr_trans,
        bins=bins,
        alpha=0.8,
    )

    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax.set_title(
        f"{kic_id}: Distribution of Transverse FTLE (Return {return_number})"
    )

    ax.set_xlabel("Transverse FTLE")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig, ax

def plot_ftle_pdf_from_state(state, plotter):
    fig, ax = plot_ftle_pdf(
        state.qr_trans,
        kic_id=state.kic_id,
        return_number=state.return_number,
        figsize=plotter.figsize,
    )

    plotter.finish(
        fig,
        key="ftle_pdf",
        state=state,
    )

    return fig, ax