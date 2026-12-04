from matplotlib import pyplot as plt


def plot_original_maximum_from_state(state, plotter):
    fig, ax = plt.subplots(figsize=plotter.figsize)

    ax.scatter(
        state.t,
        state.x,
        s=10,
        color="steelblue",
        alpha=0.6,
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Flux maxima")
    ax.set_title(f"{state.kic_id}: Original Flux Maxima")

    fig.tight_layout()

    plotter.finish(
        fig,
        key="original",
        state=state,
    )

    return fig, ax