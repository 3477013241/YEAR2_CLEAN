import matplotlib.pyplot as plt
import numpy as np


# plt.figure(figsize=(6, 6))
    # sc = plt.scatter(
    #     x[:-1],  # x = Flux[n]
    #     x[1:],  # y = Flux[n+1]
    #     c=norm_time[:-1],  # 颜色 = 归一化时间
    #     cmap='plasma',  # 颜色映射（可选 'viridis', 'cividis', 'turbo' 等）
    #     s=20,
    #     alpha=0.8
    # )
    # plt.xlabel("Flux[n]")
    # plt.ylabel("Flux[n+1]")
    # plt.title("Return Map of Combined Flux (Colored by Evolution Time)")
    # plt.grid(True, ls="--", alpha=0.4)
    # plt.colorbar(sc, label="Normalized Time Progression")  # 添加颜色条
    # plt.tight_layout()

def plot_return_map(
    x,
    x_next,
    return_number,
    time = None,
    kic_id=None,
    figsize=(6, 6),
    cmap="plasma",
    point_size=20,
    alpha=0.8,
):
    """
    Plot a return map (x_n, x_{n+1}).

    Parameters
    ----------
    x : array-like
        x_n values.
    x_next : array-like
        x_{n+1} values.
    norm_time : array-like, optional
        Normalized time for colouring each point.
        If None, points are plotted in a single colour.
    figsize : tuple
        Figure size.
    cmap : str
        Matplotlib colormap.
    point_size : float
        Marker size.
    alpha : float
        Marker transparency.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    fig, ax = plt.subplots(figsize=figsize)

    if time is None:
        ax.scatter(
            x,
            x_next,
            s=point_size,
            alpha=alpha,
        )
    else:
        norm_time = (time - np.min(time)) / \
                    (np.max(time) - np.min(time))
        sc = ax.scatter(
            x,
            x_next,
            c=norm_time[:len(x)],
            cmap=cmap,
            s=point_size,
            alpha=alpha,
        )
        fig.colorbar(sc, ax=ax, label="Normalized Time Progression")

    ax.set_xlabel(r"$x_n$")
    ax.set_ylabel(r"$x_{n+1}$")
    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax.set_title(
        f"{title_prefix}Return Map of Flux Maxima "
        f"(Return Number = {return_number})"
    )

    fig.tight_layout()
    return fig, ax

def plot_return_map_from_state(state, plotter):
    fig, ax = plot_return_map(
        state.x_n,
        state.x_next,
        return_number=state.return_number,
        time=state.t,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    plotter.finish(fig, key="return_map", state=state)

