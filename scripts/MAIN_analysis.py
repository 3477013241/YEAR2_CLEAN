

from analysis.fixed_points import *
from analysis.return_map import *
from plotting.return_map_plot import *
from analysis.surrogate_test import *
from plotting.surrogate_plot import *
from analysis.laminar_phase import *
from analysis.ftle import *
from plotting.lamina_plot import *
from plotting.UDV_plot import *
from plotting.fixed_points_instability_plot import *
from plotting.ori_max_plot import *
from src import AnalysisState, PlotManager


def load_data(state):
    data = np.load(state.file_path)
    print("Available arrays:", data.files)

    state.x = data["combined_flux_sorted"]
    state.t = data["combined_time_sorted"]

    print(f"Loaded {len(state.x)} flux maxima points.")


def run_analysis(state,threshold_parameter):
    print("\n========== Constructing return map ==========\n")
    construct_return_map_from_state(state)

    print("\n========== Analysis Surrogate Test ==========\n")
    surrogate_test_from_state(state)

    print("Nonlinear prediction error (data):", state.test_res["E_data"])
    print("Surrogate mean:", state.test_res["surrogate_mean"])
    print("Surrogate std:", state.test_res["surrogate_std"])
    print("z-score:", state.test_res["z_score"])
    print("p-value:", state.test_res["p_value"])

    if state.test_res["p_value"] < 0.01:
        print("\nResult: Reject null hypothesis → NOT noise")
    else:
        print("\nResult: Cannot reject noise hypothesis")

    print("\n========== Analysis Instability of fixed points ==========\n")
    find_fixed_points_from_state(state)
    analyze_fixed_points_from_state(state)

    print("\n========== Analysis UDV detection by transverse FTLE ==========\n")
    compute_ftle_from_state(state)

    print("\n========== Analysis Intermittency test ==========\n")
    analyze_laminar_from_state(state)



def make_plots(state, plotter):
    print("\n========== Plot Original maximum ==========\n")
    plot_original_maximum_from_state(state, plotter)

    print("\n========== Plot Return map plot ==========\n")
    plot_return_map_from_state(state, plotter)

    print("\n========== Plot Surrogate plot ==========\n")
    plot_surrogate_from_state(state, plotter)

    print("\n========== Plot Fixed points plot ==========\n")
    plot_fixed_points_from_state(state, plotter)

    print("\n========== Plot FTLE plot ==========\n")
    plot_ftle_from_state(state, plotter)

    print("\n========== Plot FTLE PDF ==========\n")
    plot_ftle_pdf_from_state(state, plotter)

    print("\n========== Plot Laminar linear plot ==========\n")
    plot_laminar_linear_from_state(state, plotter)

    print("\n========== Plot Laminar power-law plot ==========\n")
    plot_laminar_powerlaw_from_state(state, plotter)


def main():
    return_number = 1
    fixed_point_selection_percentile = 3
    delay_surr = 2
    tau_surr = 1
    neigh_k_surr = 30
    N_surr = 300
    n_iaaft_iter = 100
    neigh_k_jacobian = 30
    time_k_FTLE = 20
    threshold_parameter_laminarity = 0.25


    state = AnalysisState(
        file_path=r"C:\Users\WORKPLACE_PYTHON\YEAR2\file\output\OC\maxima_combined_009414905.npz",
        return_number=return_number,
        fixed_point_selection_percentile = fixed_point_selection_percentile,
        delay_surr = delay_surr,
        tau_surr = tau_surr,
        neigh_k_surr = neigh_k_surr,
        N_surr=N_surr,
        n_iaaft_iter=n_iaaft_iter,
        neigh_k_jacobian=neigh_k_jacobian,
        time_k_FTLE=time_k_FTLE,
        threshold_parameter_laminarity=threshold_parameter_laminarity
    )
    output_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output"

    plotter = PlotManager(
        save_fig=False,
        show_fig=True,
        show_all_at_end=True,
        dpi=600,
        figsize=(7, 5),
        output_dir=output_dir,
    )

    load_data(state)
    run_analysis(state,N_surr)
    state.save(output_dir)
    make_plots(state, plotter)
    plotter.show_all()

if __name__ == "__main__":
    main()