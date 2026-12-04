import numpy as np
from analysis.jacobian import estimate_local_slope_jacobian
from analysis.QR_decompostion import compute_ftle_qr


def compute_ftle_trajectory_no_sample_eq(
    x_n, x_next,
    cand_idx,
    neigh_k,
    time_k
):
    """
    Compute local (one-step) FTLEs around fixed points and
    finite-time Lyapunov exponents via QR over temporal neighborhoods.

    For each fixed point candidate index i:
        - compute Jacobians at indices [i-time_k, ..., i+time_k]
        - compute local FTLE at each index
        - compute one QR-based FTLE over the collected Jacobian segment

    Parameters
    ----------
    x : 1D array
        time series
    neigh_k : int
        number of neighbors for local Jacobian estimation
    time_k : int
        temporal half-window around each fixed point

    Returns
    -------
    dict with two keys:
        "local" : dict of pointwise (one-step) quantities
        "qr"    : list of dicts, one per fixed point (finite-time QR results)
    """


    # x = np.asarray(x)
    # x_n, x_next = construct_return_map(x)
    N = len(x_n)



    # containers
    local_records = []
    qr_records = []

    # loop over fixed points
    for fp_idx in cand_idx:

        J_segment = []   # Jacobians for this fixed point
        valid_dt = []    # keep track of dt actually used

        # temporal neighborhood
        for dt in range(-time_k, time_k + 1):
            idx = fp_idx + dt

            if idx < 0 or idx + 2 >= N:  # <- 注意这里加上 +2
                continue

            res = estimate_local_slope_jacobian(
                x_n, x_next, idx, neigh_k=neigh_k
            )
            if res is None:
                continue

            # local (one-step) FTLE
            eigvals = np.abs(res["eigvals"])
            eig1, eig2 = eigvals
            ftle_local = np.log(max(eig1, eig2))



            local_records.append({
                "fp_idx": fp_idx,     # anchor fixed point
                "t_idx": idx,         # actual index
                "dt": dt,             # relative offset
                "eig1": eig1,
                "eig2": eig2,
                "ftle": ftle_local,
                "J": res["J"],
                "stability": res["stability"]
            })

            J_segment.append(res["J"])
            valid_dt.append(dt)

        # === QR FTLE for this fixed point ===
        if len(J_segment) > 0:
            J_segment = np.asarray(J_segment)

            res_qr = compute_ftle_qr(J_segment)

            qr_records.append({
                "fp_idx": fp_idx,
                "qr_len": len(J_segment),
                "dt_min": np.min(valid_dt),
                "dt_max": np.max(valid_dt),

                # QR results
                "eig1_qr": res_qr["eig1"],
                "eig2_qr": res_qr["eig2"],
                "ftle_max_qr": res_qr["ftle_max"],
                "tangent_ftle_qr": res_qr["tangent_ftle"],
                "transverse_ftle_qr": res_qr["transverse_ftle"],
                "direction_label": res_qr["direction_label"],
                "Q_final": res_qr["Q_final"],
            })

    # convert local records to arrays
    local_out = {
        "fp_idx": np.array([r["fp_idx"] for r in local_records]),
        "t_idx":  np.array([r["t_idx"] for r in local_records]),
        "dt":     np.array([r["dt"] for r in local_records]),
        "eig1":   np.array([r["eig1"] for r in local_records]),
        "eig2":   np.array([r["eig2"] for r in local_records]),
        "ftle":   np.array([r["ftle"] for r in local_records]),
        "J":      np.array([r["J"] for r in local_records]),
        "stability": np.array([r["stability"] for r in local_records])
    }

    return {
        "local": local_out,
        "qr": qr_records
    }

def compute_ftle_from_state(state):
    state.ftle_res = compute_ftle_trajectory_no_sample_eq(
        state.x_n,
        state.x_next,
        neigh_k= state.neigh_k_jacobian,
        time_k=state.time_k_FTLE,
        cand_idx=state.cand_idx,
    )

    state.qr_trans = np.array([
        q["transverse_ftle_qr"] for q in state.ftle_res["qr"]
    ])

    return state.ftle_res, state.qr_trans