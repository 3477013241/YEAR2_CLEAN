import numpy as np


def construct_return_map(x, return_number = 1):
    """
    Construct the return map points (x_n, x_{n+return_number})
    from a 1D time series.

    Parameters
    ----------
    x : array-like
        Input time series.
    return_number : int, optional
        Return number (default is 1).

    Returns
    -------
    x_n : ndarray
        x[n]
    x_next : ndarray
        x[n + return_number]
    """
    x = np.asarray(x).ravel()
    return x[:-return_number], x[return_number:]

def construct_return_map_from_state(state):
    state.x_n, state.x_next = construct_return_map(
        state.x,
        return_number=state.return_number,
    )
    return state.x_n, state.x_next