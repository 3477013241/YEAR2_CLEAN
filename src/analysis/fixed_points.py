import numpy as np
from analysis.jacobian import estimate_local_slope_jacobian

def find_fixed_point_candidates(x_n, x_next, delta_percentile, top_k=5):

    x_n = np.asarray(x_n)
    x_next = np.asarray(x_next)

    delta1 = np.abs(x_next - x_n)
    delta2 = np.abs(x_next[1:] - x_n[1:])
    delta = (delta1[:-1] + delta2) / 2

    # delta_thresh interpreted as percentile
    threshold = np.percentile(delta, delta_percentile)

    candidates_idx = np.where(delta <= threshold)[0]

    if len(candidates_idx) == 0:
        candidates_idx = np.argsort(delta)[:top_k]

    return candidates_idx


def analyze_fixed_points_stability(x_n, x_next, cand_idx, neigh_k):
    """
    Detect fixed points and evaluate their stability from 1D time series x.
    """


    results = []
    for idx_cand in cand_idx:

        res = estimate_local_slope_jacobian(x_n, x_next, idx_cand, neigh_k=neigh_k)


        if res:
            results.append(res)
        print('process next fixed point')
        print()
    if not results:
        return []

    # Merge very close points to remove duplicates
    results.sort(key=lambda r: r["x_star"])
    merged = [results[0]]
    tol = 1e-3 * (np.max(x_n) - np.min(x_n))
    for r in results[1:]:
        if abs(r["x_star"] - merged[-1]["x_star"]) > tol:
            merged.append(r)
    return merged

def find_fixed_points_from_state(state):
    state.cand_idx = find_fixed_point_candidates(
        state.x_n,
        state.x_next,
        delta_percentile= state.fixed_point_selection_percentile,
    )
    return state.cand_idx


def analyze_fixed_points_from_state(state):
    state.fixed_results = analyze_fixed_points_stability(
        state.x_n,
        state.x_next,
        cand_idx=state.cand_idx,
        neigh_k=state.neigh_k_jacobian,
    )
    return state.fixed_results