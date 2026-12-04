import numpy as np


def eigenvalue_gradient(a, b, c, d, sign=1):
    D = np.sqrt((a - d)**2 + 4*b*c)

    dl_da = 0.5 * (1 + sign * (a - d)/D)
    dl_db = sign * (c / D)
    dl_dc = sign * (b / D)
    dl_dd = 0.5 * (1 - sign * (a - d)/D)

    return np.array([dl_da, dl_db, dl_dc, dl_dd])

def estimate_local_slope_jacobian(x_n, x_next, idx_cand, neigh_k, min_neighbors=5):
    """
    General 2x2 Jacobian estimation for 1D return map (any order).
    Works for first, second, 4th, 6th return maps.
    """

    x_n = np.asarray(x_n)
    x_next = np.asarray(x_next)
    N = len(x_n)

    # check bounds
    if idx_cand + 2 >= N:
        return None

    # --------------------------------------------------
    # 1️⃣ Construct state vectors (for neighborhood search)
    # --------------------------------------------------
    S = np.column_stack([x_n[:-2], x_next[:-2]])  # (x_n, x_next)
    S_star = np.array([x_n[idx_cand], x_next[idx_cand]])

    # --------------------------------------------------
    # 2️⃣ Distances in state space
    # --------------------------------------------------
    dist = np.linalg.norm(S - S_star, axis=1)
    dist[idx_cand] = np.inf  # exclude self
    nn_idx = np.argsort(dist)[:neigh_k]

    if len(nn_idx) < min_neighbors:
        return None

    # --------------------------------------------------
    # 3️⃣ Build delta matrices (fixed correspondence)
    # --------------------------------------------------
    delta_n = np.column_stack([
        x_n[nn_idx] - x_n[idx_cand],
        x_next[nn_idx] - x_next[idx_cand]
    ])

    # delta_next 第一列: x_n -> x_next
    # delta_next 第二列: x_next -> next step
    # 确保局部邻域对应
    delta_next_col2 = []
    for idx in nn_idx:
        if idx + 1 >= N:
            # 如果超出边界，用最后一个可用点
            delta_next_col2.append(x_next[N-1] - x_next[idx_cand+1])
        else:
            delta_next_col2.append(x_next[idx+1] - x_next[idx_cand+1])
    delta_next_col2 = np.array(delta_next_col2)

    delta_next = np.column_stack([
        x_next[nn_idx] - x_next[idx_cand],
        delta_next_col2
    ])

    # # 3️⃣ Build delta matrices (fixed correspondence)
    # # --------------------------------------------------
    #
    # # 排除没有有效一步后继状态的邻居
    # nn_idx = np.asarray(nn_idx, dtype=int)
    # nn_idx = nn_idx[(nn_idx >= 0) & (nn_idx + 1 < N)]
    #
    # # 确保候选点索引有效
    # if not (0 <= idx_cand < N):
    #     raise ValueError("Invalid fixed-point candidate index.")
    #
    # # 确保有足够的邻居用于局部 Jacobian 估计
    # if len(nn_idx) < 2:
    #     raise ValueError("Not enough valid neighbours for Jacobian estimation.")
    #
    # # 当前邻居相对于 fixed-point candidate 的位移
    # delta_n = np.column_stack([
    #     x_n[nn_idx] - x_n[idx_cand],
    #     x_next[nn_idx] - x_next[idx_cand]
    # ])
    #
    # # 邻居一步后继状态相对于同一 fixed-point candidate 的位移
    # delta_next = np.column_stack([
    #     x_next[nn_idx] - x_n[idx_cand],
    #     x_next[nn_idx + 1] - x_next[idx_cand]
    # ])

    # --------------------------------------------------
    # 4️⃣ Least-squares 2x2 Jacobian
    # --------------------------------------------------
    J_T, rss, _, _ = np.linalg.lstsq(
        delta_n,
        delta_next,
        rcond=None
    )

    J = J_T.T
    # 2. Residuals
    pred = delta_n @ J.T
    R = delta_next - pred

    N = delta_n.shape[0]
    p = 4

    # 3. noise variance
    sigma2 = np.sum(R ** 2) / (N - p)

    # 4. covariance of parameters


    XtX_inv = np.linalg.pinv(delta_n.T @ delta_n)

    Sigma_A = sigma2 * np.kron(np.eye(2), XtX_inv)

    # 5. eigen decomposition
    eigvals, _ = np.linalg.eig(J)

    lambda_val = np.max(np.abs(eigvals))  # choose branch

    a, b, c, d = J.flatten()

    disc = (a - d) ** 2 + 4 * b * c

    if disc >= 0:
        # ==========================
        # Real eigenvalues
        # ==========================
        D = np.sqrt(disc)

        lambda_plus = (a + d + D) / 2
        lambda_minus = (a + d - D) / 2

        if abs(lambda_plus) >= abs(lambda_minus):
            lambda_val = lambda_plus
            selected_sign = +1
        else:
            lambda_val = lambda_minus
            selected_sign = -1

        J_lambda = eigenvalue_gradient(
            a, b, c, d,
            sign=selected_sign
        )

        var_lambda = J_lambda @ Sigma_A @ J_lambda.T
        std_lambda = np.sqrt(var_lambda) / np.sqrt(neigh_k)

    else:
        # ==========================
        # Complex-conjugate eigenvalues
        # ==========================
        rho = np.sqrt(a * d - b * c)

        J_rho = np.array([
            d / (2 * rho),
            -c / (2 * rho),
            -b / (2 * rho),
            a / (2 * rho)
        ])

        var_rho = J_rho @ Sigma_A @ J_rho.T
        std_lambda = np.sqrt(var_rho) / np.sqrt(neigh_k)

        lambda_val = rho
    # If confidence_score is high, your p-value for the eigenvalue
    # being "accurate" effectively drops.
    # --------------------------------------------------
    # 5️⃣ Eigen analysis
    # --------------------------------------------------
    eigvals, eigvec = np.linalg.eig(J)

    # Stability criterion
    stability = (
        "stable" if np.all(np.abs(eigvals) < 0.995)
        else "unstable" if np.any(np.abs(eigvals) > 1.05)
        else "marginal"
    )

    eigvec = eigvec/np.linalg.norm(eigvec,axis=0)

    return {
        "x_star": x_n[idx_cand],
        "y_star": x_next[idx_cand],
        "J": J,
        "eigvals": eigvals,
        "eigvec": eigvec,
        "stability": stability,
        "neighbors": nn_idx,

        "std_lambda":std_lambda
    }