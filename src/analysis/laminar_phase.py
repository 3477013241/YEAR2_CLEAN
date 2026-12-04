import numpy as np
from powerlaw import Fit
from analysis.return_map import construct_return_map
from scipy.stats import linregress
def analyze_laminar_phases(x, threshold=None, threshold_parameter = 0.25):

    # =========================
    # 1. Preprocessing
    # =========================
    # flux = np.asarray(flux)
    #
    # # 去中值（对 intermittency 更鲁棒）
    # flux_centered = flux - np.median(flux)

    x_n, x_next =construct_return_map(x)
    # 一阶差分
    # flux_diff = np.diff(x_n, x_next, 1)
    flux_diff = x_next - x_n

    # 自动阈值
    if threshold is None:

        threshold = threshold_parameter * np.std(flux_diff)

        print(f"🔧 Auto threshold set to {threshold:.4e} (0.2 × std)")


    # laminar 判据
    is_laminar = np.abs(flux_diff) < threshold

    # =========================
    # 2. Laminar segment detection
    # =========================
    laminar_lengths = []
    count = 0
    for val in is_laminar:
        if val:
            count += 1
        else:
            if count > 0:
                laminar_lengths.append(count)
                count = 0
    if count > 0:
        laminar_lengths.append(count)

    if len(laminar_lengths) == 0:
        print(f"⚠️ No laminar segments found (threshold={threshold:.3e})")
        return np.array([]), np.array([]), np.array([])

    laminar_lengths = np.asarray(laminar_lengths)
    print(f"✅ Detected {len(laminar_lengths)} laminar segments")
    print("Number of laminar points:", np.sum(is_laminar))
    print("Number of laminar segments:", len(laminar_lengths))
    # =========================
    # 3. Histogram (PDF)
    # =========================
    counts, bin_edges = np.histogram(
        laminar_lengths,
        bins='auto',
        density=True
    )

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])


    return laminar_lengths, counts, bin_centers


def fit_powerlaw_histogram_only(laminar_lengths):
    laminar_lengths = np.asarray(laminar_lengths)

    counts, bin_edges = np.histogram(
        laminar_lengths,
        bins='auto',
        density=True
    )

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    valid = counts > 0

    if np.sum(valid) < 3:
        return None

    log_bins = np.log10(bin_centers[valid])
    log_counts = np.log10(counts[valid])

    slope, intercept, r_value, _, _ = linregress(log_bins, log_counts)

    return {
        "alpha": -slope,
        "slope": slope,
        "intercept": intercept,
        "r2": r_value ** 2,
        "n_bins": np.sum(valid),

        "counts": counts,
        "bin_centers": bin_centers,
        "valid": valid,
    }

def bootstrap_powerlaw_histogram(laminar_lengths, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    laminar_lengths = np.asarray(laminar_lengths)

    alphas = []
    r2s = []
    n_bins_list = []

    for _ in range(n_boot):
        sample = rng.choice(
            laminar_lengths,
            size=len(laminar_lengths),
            replace=True
        )

        result = fit_powerlaw_histogram_only(sample)

        if result is not None:
            alphas.append(result["alpha"])
            r2s.append(result["r2"])
            n_bins_list.append(result["n_bins"])

    alphas = np.asarray(alphas)
    r2s = np.asarray(r2s)
    n_bins_list = np.asarray(n_bins_list)

    print("Bootstrap histogram-fit results")
    print("--------------------------------")
    print(f"N bootstrap used = {len(alphas)}")
    print(f"alpha mean = {np.mean(alphas):.3f}")
    print(f"alpha std  = {np.std(alphas):.3f}")
    print(
        f"alpha 95% CI = "
        f"[{np.percentile(alphas, 2.5):.3f}, "
        f"{np.percentile(alphas, 97.5):.3f}]"
    )
    print(f"R2 mean = {np.mean(r2s):.3f}")
    print(f"R2 std  = {np.std(r2s):.3f}")
    print(f"median nonzero bins = {np.median(n_bins_list):.0f}")

    return alphas, r2s, n_bins_list

def analyze_laminar_from_state(state):
    state.laminar_lengths, state.counts, state.bin_centers = analyze_laminar_phases(
        state.x, threshold_parameter = state.threshold_parameter_laminarity

    )
    return state.laminar_lengths, state.counts, state.bin_centers

def powerlaw_fit_from_state(state):
    fit = Fit(state.laminar_lengths, discrete=True)

    state.fit_result = {
        "alpha": fit.alpha,
        "xmin": fit.xmin,
        "D": fit.D,
        "fit_object": fit,
    }

    return fit

