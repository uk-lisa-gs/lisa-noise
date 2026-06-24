# Licensed under an apache style license -- see LICENSE.md

"""Knot placement and initialisation for the unmodelled XYZ noise splines.

The unmodelled model fits the six independent components of the Hermitian XYZ
covariance directly — three auto-PSDs (``xx``, ``yy``, ``zz``) and three
cross-spectra (``xy``, ``yz``, ``xz``) — with no detector geometry propagated.
This module places a shared log-spaced knot grid and sets a flat constant
initial value per component; the wide prior lets the optimiser find the rest.

The only geometry used is the mean light-travel-time, which fixes the TDI null
frequencies ``k / 2L`` where the inverted Lorentzians are pinned.
"""

import numpy as np

# Component name → (row, col) in the 3x3 XYZ covariance.
COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")
COMPONENT_INDEX = {
    "xx": (0, 0),
    "yy": (1, 1),
    "zz": (2, 2),
    "xy": (0, 1),
    "yz": (1, 2),
    "xz": (0, 2),
}
_AUTO = {"xx", "yy", "zz"}

# Cross knots start this many decades below the auto knots (with negative sign)
# so the flat seed covariance is positive definite.
_CROSS_OFFSET_DEX = 0.5


def _null_frequencies(ltts, science_band, harmonics):
    """TDI turning-point frequencies ``k / (2L)`` inside the science band."""
    l_mean = float(np.mean(np.asarray(ltts)))
    f_lo, f_hi = science_band
    k = np.arange(1, int(harmonics) + 1)
    f0 = k / (2.0 * l_mean)
    return f0[(f0 > f_lo) & (f0 < f_hi)]


def build_xyz_knots(
    ltts,
    science_band=(1e-4, 1e-1),
    n_knots=12,
    init_log10_value=-40.0,
    harmonics=6,
    q=20.0,
    window_decades=0.15,
):
    """Place knots, set flat initial values, and pin the Lorentzians.

    A single log-spaced knot grid (one fixed ghost knot on each side) is shared
    across the six components. Every knot starts at a flat constant value
    (cross components offset below the autos and given a negative sign so the
    seed covariance is positive definite). The inverted Lorentzians are fixed at
    the TDI nulls and expressed in log10-frequency, so they ride along in the
    ``data`` vector that
    :func:`~lisa_noise.spline.spline_plus_inverse_lorentzian` already expects.

    Parameters
    ----------
    ltts : (6,) array
        Light travel times (seconds) for the segment; the mean sets the null
        frequencies.
    science_band : (f_min, f_max), optional
        Band in Hz. Default ``(1e-4, 1e-1)``.
    n_knots : int, optional
        Number of free knots per component (log-spaced in-band). Default 12.
    init_log10_value : float, optional
        Flat initial log10 magnitude for the auto-PSD knots. Default -40.
    harmonics : int, optional
        Highest TDI null harmonic ``k`` to pin a Lorentzian at. Default 6.
    q : float, optional
        Lorentzian quality factor (sets the dip width). Default 20.
    window_decades : float, optional
        Half-width (decades) of the region each dip is applied over. Default 0.15.

    Returns
    -------
    dict with keys:

    - ``'knot_log_freq'`` — ``(N_knots,)`` knot positions in log10(Hz)
    - ``'ghost_mask'``    — ``(N_knots,)`` bool, True for fixed ghost knots
    - ``'components'``    — ``{name: {'log10_value', 'sign'}}`` per component
    - ``'lorentz_flat'``  — ``(4 * n_lorentz,)`` fixed Lorentzian params
    - ``'n_lorentz'``     — number of Lorentzians
    """
    f_lo, f_hi = science_band

    # Shared knot grid: n_knots free knots in-band, one ghost each side.
    free_freq = np.geomspace(f_lo, f_hi, int(n_knots))
    knot_freq = np.concatenate([[f_lo * 0.7], free_freq, [f_hi * 1.5]])
    knot_log_freq = np.log10(knot_freq)
    eps = 1e-10
    ghost_mask = (knot_freq < f_lo * (1 - eps)) | (knot_freq > f_hi * (1 + eps))

    # Lorentzians pinned at the TDI nulls, in log10-frequency.
    nulls = _null_frequencies(ltts, science_band, harmonics)
    f0_log = np.log10(nulls)
    n_lorentz = len(nulls)
    lorentz_flat = np.column_stack(
        [f0_log, np.full(n_lorentz, float(q)),
         f0_log - window_decades, f0_log + window_decades]
    ).reshape(-1)

    # Flat constant seed per component.
    components = {}
    for comp in COMPONENTS:
        is_auto = comp in _AUTO
        level = init_log10_value if is_auto else init_log10_value - _CROSS_OFFSET_DEX
        components[comp] = {
            "log10_value": np.full(len(knot_freq), level),
            "sign": 1.0 if is_auto else -1.0,
        }

    return {
        "knot_log_freq": knot_log_freq,
        "ghost_mask": ghost_mask,
        "components": components,
        "lorentz_flat": lorentz_flat,
        "n_lorentz": n_lorentz,
    }
