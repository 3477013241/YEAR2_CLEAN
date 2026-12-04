import numpy as np
import matplotlib.pyplot as plt


def plot_return_map_fixed_points(
    x_n,
    x_next,
    results,
    return_number=1,
    kic_id=None,
    figsize=(7, 6),
    point_size=10,
    show_info=True,
):
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()

    if show_info:
        for r in results:
            eigvals_str = ", ".join(f"{eig:.3f}" for eig in r["eigvals"])
            sigma = r["std_lambda"]

            print(
                f"x* = {r['x_star']:.5f}, "
                f"eigvals = [{eigvals_str}], "
                f"stability = {r['stability']}, "
                f"sigma_lambda = {sigma}"
            )

    # Return map background
    ax1.scatter(
        x_n,
        x_next,
        s=point_size,
        color="gray",
        alpha=0.5,
        label="Return map",
    )

    # y = x line
    xmin, xmax = np.min(x_n), np.max(x_n)
    ax1.plot(
        [xmin, xmax],
        [xmin, xmax],
        "r--",
        label=r"$y=x$",
    )

    for r in results:
        eigvals = np.asarray(r["eigvals"])
        eigen_max = np.max(np.abs(eigvals))
        sigma = r["std_lambda"]

        lower = eigen_max - 2 * sigma
        upper = eigen_max + 2 * sigma

        color = (
            "green" if upper < 1
            else "red" if lower > 1
            else "yellow"
        )

        if show_info:
            count = np.sum(np.abs(eigvals) > 1)
            print(f"Result has {count} eigenvalues with magnitude > 1")

        idx = np.argmin(np.abs(x_n - r["x_star"]))
        y_real = x_next[idx]

        ax1.scatter(
            r["x_star"],
            y_real,
            s=100,
            c=color,
            edgecolor="black",
            zorder=3,
        )

        ax1.plot(
            [r["x_star"], r["x_star"]],
            [r["x_star"], y_real],
            "k:",
            alpha=0.5,
        )

        ax2.errorbar(
            r["x_star"],
            eigen_max,
            yerr=sigma,
            fmt="o",
            color="black",
            capsize=4,
            zorder=4,
        )

    ax1.set_xlabel(r"$x_n$")
    ax1.set_ylabel(fr"$x_{{n+{return_number}}}$")
    ax2.set_ylabel("Maximum eigenvalue with uncertainty")

    title_prefix = f"{kic_id}: " if kic_id is not None else ""

    ax1.set_title(
        f"{title_prefix}Return Map with Fixed Points of Flux Maxima "
        f"(Return Number = {return_number})"
    )

    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    fig.tight_layout()

    return fig, ax1, ax2

def plot_fixed_points_from_state(state, plotter):
    fig, ax1, ax2 = plot_return_map_fixed_points(
        state.x_n,
        state.x_next,
        state.fixed_results,
        return_number=state.return_number,
        kic_id=state.kic_id,
        figsize=plotter.figsize,
    )

    plotter.finish(fig, key="fixed_points", state=state)


   # for r in np.array(results):
    #
    #     eigvals_str = ", ".join(f"{eig:.3f}" for eig in r['eigvals'])
    #
    #     print(f"x* = {r['x_star']:.5f}, eigvals = [{eigvals_str}], stability = {r['stability']}")
    #
    # fig, ax1 = plt.subplots()
    # ax2 = ax1.twinx()  # ← this creates the right y-axis
    # ax1.scatter(x_n, x_next, s=10, color="gray", alpha=0.5)
    #
    # ax1.plot(
    #     [min(x_n), max(x_n)],
    #     [min(x_n), max(x_n)],
    #     "r--",
    #     label="y = x"
    # )
    # for r in np.array(results):
    #     eigvals_str = ", ".join(f"{eig:.3f}" for eig in r['eigvals'])
    #     # Use a list comprehension to filter, then get the length
    #     count = len([eig for eig in r['eigvals'] if abs(eig) > 1])
    #
    #     eigen_max = max(abs(r["eigvals"]))
    #
    #     sigma = r["std_lambda"]
    #
    #     lower = eigen_max - 2 * sigma
    #     upper = eigen_max + 2 * sigma
    #     # We check if the range [mean - 2*std, mean + 2*std] excludes zero
    #
    #     print(f"Result has {count} eigenvalues with magnitude > 1")
    #
    #
    #
    #     color_sig0 = (
    #           "green" if count == 0
    #           else "yellow" if count == 1
    #           else "red"
    #     )
    #
    #     color_sig1 = (
    #         "green" if r["stability"] == "stable"
    #         else "yellow" if r["stability"] == "marginal"
    #         else "red"
    #     )
    #
    #
    #     color_sig2 = (
    #         "green" if r["stability"] == "stable"
    #         else "yellow" if r["stability"] == "marginal"
    #         else "red"
    #     )
    #
    #     color_sig3 = (
    #         "green" if upper < 1
    #         else "red" if lower > 1
    #         else "yellow"
    #     )
    #
    #
    #     # find the actual data point closest to x*
    #     idx = np.argmin(np.abs(x_n - r["x_star"]))
    #     r["x_star"] = r["x_star"]
    #     y_real = x_next[idx]
    #
    #     ax1.scatter(r["x_star"], y_real, s=100, c=color_sig3, edgecolor="black", zorder=3)
    #
    #
    #
    #     # right axis (error magnitude)
    #     ax2.errorbar(
    #         r["x_star"],
    #         eigen_max,
    #         yerr=r["std_lambda"],
    #         fmt='o',
    #         color='black',
    #         capsize=4,
    #         zorder=4
    #     )
    #
    #     plt.plot([r["x_star"], r["x_star"]], [r["x_star"], y_real], "k:", alpha=0.5)
    #
    #
    # ax1.set_xlabel(r"$x_n$")
    # ax1.set_ylabel(f"$x_{{n+{return_number}}}$")
    # ax2.set_ylabel("Value & Error  0f Maximum eigenvalue ")
    #
    #
    # plt.title(f"Return Map with fixed points of Flux Maxima of return number {return_number}")
    # plt.legend()
    # plt.grid(True)
    # plt.show()
    #