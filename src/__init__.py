
import matplotlib.pyplot as plt
import re
from pathlib import Path
from dataclasses import dataclass, field, fields

import numpy as np
import joblib


@dataclass
class AnalysisState:

    file_path: str

    return_number: int = 1
    fixed_point_selection_percentile: int = 3
    delay_surr: int = 2
    tau_surr: int = 1
    neigh_k_surr: int = 50
    N_surr: int = 300
    n_iaaft_iter: int = 100
    neigh_k_jacobian: int = 20
    time_k_FTLE: int = 10
    threshold_parameter_laminarity: float = 0.25

    x: np.ndarray = None
    t: np.ndarray = None

    x_n: np.ndarray = None
    x_next: np.ndarray = None

    test_res: dict = field(default_factory=dict)

    cand_idx: np.ndarray = None
    fixed_results: list = field(default_factory=list)

    ftle_res: dict = field(default_factory=dict)
    qr_trans: np.ndarray = None

    laminar_lengths: np.ndarray = None
    laminar_lengths1: np.ndarray = None
    counts: np.ndarray = None
    bin_centers: np.ndarray = None
    fit_result: dict = field(default_factory=dict)

    def __post_init__(self):

        filename = Path(self.file_path).stem
        match = re.search(r"(\d{6,9})", filename)

        if match:
            self.kic_id = f"KIC {match.group(1)}"
        else:
            self.kic_id = "Unknown KIC"

    # ========================================================
    # Save current AnalysisState
    # ========================================================

    def save(self, output_dir):

        # User-defined output directory
        output_dir = Path(output_dir)

        # Get KIC folder name, consistent with PlotManager
        kic = self.kic_id.replace(" ", "_")

        # Create KIC-specific AnalysisState folder
        save_dir = output_dir / kic / "AnalysisState"
        save_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename for each return_number
        save_path = save_dir / (
            f"analysis_state_{kic}_return_{self.return_number}.joblib"
        )

        # Save the complete AnalysisState object
        joblib.dump(
            self,
            save_path,
            compress=3
        )

        print(f"AnalysisState saved: {save_path}")

        return save_path

    # ========================================================
    # Load saved AnalysisState
    # ========================================================

    @classmethod
    def load(cls, file_path):

        state = joblib.load(file_path)

        if not isinstance(state, cls):
            raise TypeError("Loaded object is not an AnalysisState")

        return state



class PlotManager:

    def __init__(
        self,
        save_fig=True,
        show_fig=False,
        show_all_at_end=False,
        dpi=600,
        figsize=(7, 5),
        output_dir="output",
    ):

        if show_fig and show_all_at_end:
            print(
                "Warning: 'show_all_at_end' is ignored "
                "because 'show_fig=True'."
            )

        self.save_fig = save_fig
        self.show_fig = show_fig
        self.show_all_at_end = show_all_at_end

        self.dpi = dpi
        self.figsize = figsize

        self.output_dir = Path(output_dir)

        self._figures = []

        self.paths = {
            "original": "Original/original_maxima.png",
            "return_map": "ReturnMap/return_map.png",
            "surrogate": "Surrogate/surrogate.png",
            "fixed_points": "Fixed_Points/fixed_points.png",
            "ftle_pdf": "FTLE/transverse_ftle_pdf.png",
            "ftle": "FTLE/transverse_ftle.png",
            "laminar_linear": "Laminar/laminar_linear.png",
            "laminar_powerlaw": "Laminar/laminar_powerlaw.png",
        }

    def get_path(self, key, state):

        if key not in self.paths:
            raise KeyError(f"Unknown plot key: {key}")

        subpath = Path(self.paths[key])

        stem = subpath.stem
        suffix = subpath.suffix

        kic = state.kic_id.replace(" ", "_")

        if key in {
            "return_map",
            "fixed_points",
            "ftle",
            "ftle_pdf",
        }:
            filename = (
                f"{stem}_{kic}_return_"
                f"{state.return_number}{suffix}"
            )
        else:
            filename = f"{stem}_{kic}{suffix}"

        subpath = subpath.with_name(filename)

        return self.output_dir / kic / subpath

    def finish(self, fig, key, state):

        if self.save_fig:
            path = self.get_path(key, state)

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            fig.savefig(
                path,
                dpi=self.dpi,
                bbox_inches="tight",
            )

            print(f"Saved: {path}")

        if self.show_fig:
            plt.show()
            plt.close(fig)

        else:
            if self.show_all_at_end:
                self._figures.append(fig)
            else:
                plt.close(fig)

    def show_all(self):

        if not self.show_all_at_end:
            return

        plt.show()

        for fig in self._figures:
            plt.close(fig)

        self._figures.clear()