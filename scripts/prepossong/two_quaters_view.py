import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from prepossing.function import process_file


# ============================================================
# 1. Parameters
# ============================================================

fits_file_1 = (
    r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject"
    r"\test\KEB\plot_time_series\plot_by_kic\009414905"
    r"\kplr009414905-2010265121752_llc.fits"
)

fits_file_2 = (
    r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject"
    r"\test\KEB\plot_time_series\plot_by_kic\004071600"
    r"\kplr004071600-2010355172524_llc.fits"
)

Porb_1 = 0.4565263
Porb_2 = 1.6746345

DEFAULT_CHUNK_MEM = 200e6

FIGSIZE = (7.2, 4.2)
DPI = 600

# Automatic axis margins
X_MARGIN = 0.01
Y_MARGIN = 0.03

# Save figure
SAVE_FIGURE = False

output_dir = (
    r"C:\Users\WORKPLACE_PYTHON\YEAR2\file\output\OC"
)


# ============================================================
# 2. Process one FITS
# ============================================================

def load_single_fits(fits_file, porb):

    if not os.path.isfile(fits_file):
        raise FileNotFoundError(
            f"FITS file not found: {fits_file}"
        )

    print(f"\nProcessing: {fits_file}")

    result = process_file(
        fits_file,
        porb,
        DEFAULT_CHUNK_MEM
    )

    if result is None:
        raise RuntimeError(
            f"No result returned for {fits_file}"
        )

    if not result.get("success", False):
        raise RuntimeError(
            f"Processing failed: {result.get('error')}"
        )

    data = {
        "time": np.asarray(
            result["gpr_time_clean"], dtype=float
        ),

        "flux": np.asarray(
            result["detrended_flux"], dtype=float
        ),

        "max1_time": np.asarray(
            result["max1_times"], dtype=float
        ),

        "max1_flux": np.asarray(
            result["max1_flux"], dtype=float
        ),

        "max2_time": np.asarray(
            result["max2_times"], dtype=float
        ),

        "max2_flux": np.asarray(
            result["max2_flux"], dtype=float
        ),

        "name": os.path.basename(fits_file)
    }

    if len(data["time"]) != len(data["flux"]):
        raise ValueError(
            "GP time and detrended flux lengths do not match."
        )

    return data


# ============================================================
# 3. Automatically adjust X/Y axis limits
# ============================================================

def auto_adjust_axes(
    ax,
    data,
    x_margin=0.01,
    y_margin=0.03
):

    # Combine all time values
    all_time = np.concatenate([
        data["time"],
        data["max1_time"],
        data["max2_time"]
    ])

    # Combine all flux values
    all_flux = np.concatenate([
        data["flux"],
        data["max1_flux"],
        data["max2_flux"]
    ])

    # Remove invalid values
    all_time = all_time[
        np.isfinite(all_time)
    ]

    all_flux = all_flux[
        np.isfinite(all_flux)
    ]

    if len(all_time) == 0:
        raise ValueError("No valid time data.")

    if len(all_flux) == 0:
        raise ValueError("No valid flux data.")

    # --------------------------------------------------------
    # X-axis
    # --------------------------------------------------------

    xmin = np.min(all_time)
    xmax = np.max(all_time)

    xrange = xmax - xmin

    if xrange == 0:
        xrange = 1.0

    xpad = xrange * x_margin

    ax.set_xlim(
        xmin - xpad,
        xmax + xpad
    )

    # --------------------------------------------------------
    # Y-axis
    # --------------------------------------------------------

    ymin = np.min(all_flux)
    ymax = np.max(all_flux)

    yrange = ymax - ymin

    if yrange == 0:
        yrange = max(abs(ymin) * 0.05, 0.01)

    ypad = yrange * y_margin

    ax.set_ylim(
        ymin - ypad,
        ymax + ypad
    )


# ============================================================
# 4. Plot one panel
# ============================================================

def plot_panel(ax, data, panel_label):

    COLOR_FLUX = "#555555"
    COLOR_MAX1 = "#2166AC"
    COLOR_MAX2 = "#B2182B"

    # --------------------------------------------------------
    # Detrended flux
    # --------------------------------------------------------

    ax.scatter(
        data["time"],
        data["flux"],
        s=0.65,
        color=COLOR_FLUX,
        alpha=0.40,
        linewidths=0,
        rasterized=True,
        label="Detrended flux",
        zorder=1
    )

    # --------------------------------------------------------
    # MAX1
    # --------------------------------------------------------

    ax.scatter(
        data["max1_time"],
        data["max1_flux"],
        s=9,
        color=COLOR_MAX1,
        alpha=0.95,
        linewidths=0,
        label="MAX1",
        zorder=3
    )

    # --------------------------------------------------------
    # MAX2
    # --------------------------------------------------------

    ax.scatter(
        data["max2_time"],
        data["max2_flux"],
        s=9,
        color=COLOR_MAX2,
        alpha=0.95,
        linewidths=0,
        label="MAX2",
        zorder=3
    )

    # --------------------------------------------------------
    # Panel label
    # --------------------------------------------------------

    ax.text(
        0.03,
        0.97,
        panel_label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left"
    )

    # --------------------------------------------------------
    # Axis labels
    # --------------------------------------------------------

    ax.set_xlabel("Time (BKJD)")

    # --------------------------------------------------------
    # Tick locators
    # --------------------------------------------------------

    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=4)
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    ax.xaxis.set_minor_locator(
        AutoMinorLocator(2)
    )

    ax.yaxis.set_minor_locator(
        AutoMinorLocator(2)
    )

    # --------------------------------------------------------
    # Tick appearance
    # --------------------------------------------------------

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        length=3,
        width=0.65,
        pad=3
    )

    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        length=1.5,
        width=0.45
    )

    ax.grid(False)

    # --------------------------------------------------------
    # Automatic axis limits
    # --------------------------------------------------------

    auto_adjust_axes(
        ax,
        data,
        x_margin=X_MARGIN,
        y_margin=Y_MARGIN
    )



def plot_two_fits(data1, data2, figsize=(8, 8), save_path=None, dpi=600):
    with plt.rc_context({
        "font.family": "Arial", "font.size": 8, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
        "axes.linewidth": 0.65, "pdf.fonttype": 42,
        "ps.fonttype": 42, "savefig.dpi": dpi
    }):
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=False, sharey=False)

        for ax, data, label in zip(axes, (data1, data2), ("(a)", "(b)")):
            plot_panel(ax, data, label)
            auto_adjust_axes(ax, data, x_margin=X_MARGIN, y_margin=Y_MARGIN)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="y", left=True, right=False, labelleft=True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set(xlabel="Time (BKJD)", ylabel="Detrended GP fitted flux")

        axes[0].legend(loc="lower left", frameon=False, markerscale=1.5,
                       handletextpad=0.3, labelspacing=0.25)

        fig.subplots_adjust(left=0.12, right=0.97, bottom=0.10, top=0.97, hspace=0.32)

        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

        plt.show()
        plt.close(fig)



# ============================================================
# 6. Main
# ============================================================

def main():

    # First FITS
    data1 = load_single_fits(
        fits_file_1,
        Porb_1
    )

    # Second FITS
    data2 = load_single_fits(
        fits_file_2,
        Porb_2
    )


    # Plot
    plot_two_fits(
        data1,
        data2,
        figsize=FIGSIZE,
        dpi=DPI
    )


if __name__ == "__main__":
    main()