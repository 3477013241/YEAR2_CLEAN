import numpy as np


def compute_ftle_qr(jac_list):
    """
    Compute finite-time Lyapunov exponents via continuous QR method
    without grouping.

    Parameters
    ----------
    jac_list : array-like, shape (N, 2, 2)
        Jacobians along trajectory

    Returns
    -------
    dict containing:
        eig1, eig2           : FTLEs (ordered as QR gives)
        ftle_max             : max FTLE
        tangent_ftle         : FTLE along tangent direction
        transverse_ftle      : FTLE along transverse direction
        direction_label      : which eigenvector is tangent-like
        Q_final              : final orthonormal basis
    """
    jac_list = np.asarray(jac_list)
    N = len(jac_list)

    # tangent and normal directions
    t = np.array([1.0, 1.0])
    t /= np.linalg.norm(t)
    n = np.array([1.0, -1.0])
    n /= np.linalg.norm(n)

    # QR initialization
    Q = np.eye(2)
    lyap_sum = np.zeros(2)

    for J in jac_list:
        Q, R = np.linalg.qr(J @ Q)

        # ===== 新增方案 B 检查 =====
        diagR = np.abs(np.diag(R))
        # if np.any(diagR < 1e-100):  # 阈值可调
        #     continue  # 跳过这个时间点，不累加 FTLE

        lyap_sum += np.log(diagR)

    # finite-time Lyapunov exponents
    lyap_avg = lyap_sum / N
    eig1, eig2 = lyap_avg
    ftle_max = max(eig1, eig2)

    # === tangent / transverse identification ===
    v1 = Q[:, 0]
    v2 = Q[:, 1]

    proj1_t = abs(v1 @ t)
    proj1_n = abs(v1 @ n)

    if proj1_t > proj1_n:
        tangent_ftle = eig1
        transverse_ftle = eig2
        direction_label = "eig1_tangent"
    else:
        tangent_ftle = eig2
        transverse_ftle = eig1
        direction_label = "eig2_tangent"

    return {
        "eig1": eig1,
        "eig2": eig2,
        "ftle_max": ftle_max,
        "tangent_ftle": tangent_ftle,
        "transverse_ftle": transverse_ftle,
        "direction_label": direction_label,
        "Q_final": Q
    }