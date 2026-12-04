import numpy as np
from sklearn.neighbors import NearestNeighbors
from joblib import Parallel, delayed
from scipy.stats import norm
import neurokit2 as nk

def nonlinear_prediction_error(x, m=2, tau=1, k=50):
    """
    Sugihara–May nonlinear local prediction error
    """

    x = np.asarray(x)
    N = len(x)

    # delay embedding
    M = N - (m - 1) * tau - 1
    if M <= k:
        return np.nan

    X = np.zeros((M, m))
    Y = np.zeros(M)

    for i in range(M):
        for j in range(m):
            X[i, j] = x[i + j * tau]
        Y[i] = x[i + m * tau]

    # nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nbrs.kneighbors(X)

    preds = []

    for i in range(M):

        neigh = idx[i, 1:]  # exclude itself
        pred = np.mean(Y[neigh])

        preds.append((Y[i] - pred) ** 2)

    return np.mean(preds)

# def nonlinear_prediction_error(x, m=2, tau=1):
#     """
#     Sugihara-May simplex nonlinear prediction error.
#
#     Parameters
#     ----------
#     x : array-like
#         Scalar time series.
#     m : int
#         Embedding dimension.
#     tau : int
#         Time delay.
#
#     Returns
#     -------
#     npe : float
#         Mean squared one-step prediction error.
#     """
#
#     x = np.asarray(x, dtype=float)
#     N = len(x)
#
#     # --------------------------------------------------
#     # Delay embedding
#     # --------------------------------------------------
#     M = N - m * tau
#
#     if M <= m + 1:
#         return np.nan
#
#     X = np.zeros((M, m))
#     Y = np.zeros(M)
#
#     for i in range(M):
#         for j in range(m):
#             X[i, j] = x[i + j * tau]
#
#         # one-step future value
#         Y[i] = x[i + m * tau]
#
#     # --------------------------------------------------
#     # Sugihara-May simplex:
#     # use E + 1 nearest neighbours
#     # --------------------------------------------------
#     k = m + 1
#
#     nbrs = NearestNeighbors(
#         n_neighbors=k + 1
#     ).fit(X)
#
#     dist, idx = nbrs.kneighbors(X)
#
#     errors = []
#
#     for i in range(M):
#
#         # exclude the point itself
#         neigh = idx[i, 1:]
#         d = dist[i, 1:]
#
#         # --------------------------------------------------
#         # Sugihara-May exponential distance weighting
#         #
#         # w_j = exp(-d_j / d_1)
#         # --------------------------------------------------
#         d1 = d[0]
#
#         # Protect against duplicated points / d1 = 0
#         if d1 == 0:
#             positive = d[d > 0]
#
#             if len(positive) > 0:
#                 d1 = positive[0]
#             else:
#                 weights = np.ones(k) / k
#                 pred = np.sum(weights * Y[neigh])
#                 errors.append((Y[i] - pred) ** 2)
#                 continue
#
#         weights = np.exp(-d / d1)
#
#         # normalize weights
#         weights /= np.sum(weights)
#
#         # local simplex prediction
#         pred = np.sum(weights * Y[neigh])
#
#         # squared prediction error
#         errors.append((Y[i] - pred) ** 2)
#
#     return np.mean(errors)

def iaaft_surrogate(x, n_iaaft_iter):
    """
    Generate one IAAFT surrogate
    """

    x = np.asarray(x)
    N = len(x)

    sorted_x = np.sort(x)
    amp = np.abs(np.fft.rfft(x))

    s = np.random.permutation(x)

    for _ in range(n_iaaft_iter):

        # enforce spectrum
        s_fft = np.fft.rfft(s)
        s = np.fft.irfft(amp * np.exp(1j * np.angle(s_fft)), n=N)

        # enforce amplitude distribution
        ranks = np.argsort(np.argsort(s))
        s = sorted_x[ranks]

    return s



def surrogate_stat(x, n_iaaft_iter, delay_surr, tau_surr, neigh_k_surr):

    surr = iaaft_surrogate(x, n_iaaft_iter)

    # nonlinear prediction error
    npe = nonlinear_prediction_error(
        surr,
        m=delay_surr,
        tau=tau_surr,
        k=neigh_k_surr
    )
    # npe = nonlinear_prediction_error(
    #     surr,
    #     m=delay_surr,
    #     tau=tau_surr,
    #
    # )

    # Lempel-Ziv complexity
    lzc, info_lzc = nk.complexity_lempelziv(surr)

    return npe, lzc


def surrogate_test_nonlinearity(
    x,
    N_surr,
    n_iaaft_iter,
    delay_surr,
    tau_surr,
    neigh_k_surr,
    n_jobs=-1
):

    print("Computing statistic for original data...")

    E_data = nonlinear_prediction_error(
        x,
        m=delay_surr,
        tau=tau_surr,
        k=neigh_k_surr
    )
    # E_data = nonlinear_prediction_error(
    #     x,
    #     m=delay_surr,
    #     tau=tau_surr,
    # )

    # Lempel-Ziv complexity of original data
    lzc_data, info_lzc = nk.complexity_lempelziv(x)

    print("Generating surrogates in parallel...")

    surr_results = Parallel(n_jobs=n_jobs)(
        delayed(surrogate_stat)(
            x,
            n_iaaft_iter,
            delay_surr,
            tau_surr,
            neigh_k_surr
        )
        for _ in range(N_surr)
    )

    # Separate NPE and LZC results
    surr_stats = np.array([r[0] for r in surr_results])
    lzc_surr_stats = np.array([r[1] for r in surr_results])

    mu = np.mean(surr_stats)
    sigma = np.std(surr_stats)

    z = (E_data - mu) / sigma
    p_value = norm.cdf(z)

    return {
        "E_data": E_data,
        "surrogate_mean": mu,
        "surrogate_std": sigma,
        "z_score": z,
        "p_value": p_value,
        "surrogate_values": surr_stats,
        "lzc_data": lzc_data,
        "lzc_surrogate_values": lzc_surr_stats
    }
def surrogate_test_from_state(state):
    state.test_res = surrogate_test_nonlinearity(
        x=state.x,
        N_surr=state.N_surr,
        n_iaaft_iter=state.n_iaaft_iter,
        delay_surr = state.delay_surr,
        tau_surr = state.tau_surr,
        neigh_k_surr = state.neigh_k_surr
    )
    return state.test_res