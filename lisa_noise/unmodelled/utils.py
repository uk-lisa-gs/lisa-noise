# Licensed under an apache style license -- see LICENSE.md
import numpy as np


def AET_from_XYZ(data):
    """Transform data from the XYZ to the AET representation

    The transformation is linear, so it can be applied to the time series or to
    their Fourier transforms.

    Parameters
    ----------
    data: np.ndarray
        array of shape (N, 3) with the X, Y and Z channels as columns

    Returns
    -------
    np.ndarray
        array of shape (N, 3) with the A, E and T channels as columns
    """
    X, Y, Z = np.asarray(data).T
    return np.column_stack(
        [
            (Z - X) / 2**0.5,
            (X - 2 * Y + Z) / 6**0.5,
            (X + Y + Z) / 3**0.5,
        ]
    )
