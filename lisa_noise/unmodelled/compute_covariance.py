# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from lisa_noise.spline import spline_plus_inverse_lorentzian
from lisa_noise.unmodelled.knots import COMPONENT_INDEX, COMPONENTS

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult

_LN10 = math.log(10.0)


class UnmodelledNoiseModel:
    """Spline + fixed-Lorentzian model of the XYZ noise covariance.

    Each of the six independent covariance components is a
    :func:`~lisa_noise.spline.spline_plus_inverse_lorentzian`: a cubic spline in
    log10-frequency plus inverted Lorentzians pinned at the TDI nulls. The
    Lorentzian parameters are fixed (see
    :func:`~lisa_noise.unmodelled.knots.build_xyz_knots`); only the spline knot
    values are free.

    Mirrors the call structure of
    :class:`~lisa_noise.modelled.compute_covariance.TDI2NoiseModel`: the model
    is bound to a fixed frequency grid, and ``__call__(freq_array, params)``
    ignores ``freq_array`` and returns the ``(Nf, 3, 3)`` covariance.

    Parameters
    ----------
    freq : (Nf,) array
        Frequency grid in Hz.
    knots : dict
        Output of :func:`~lisa_noise.unmodelled.knots.build_xyz_knots`.
    smoothing_window : int or None, optional
        Savitzky-Golay window applied to each evaluated PSD. Default 5.
    smoothing_poly : int, optional
        Savitzky-Golay polynomial order. Default 2.
    """

    def __init__(
        self,
        freq: np.ndarray,
        knots: dict,
        smoothing_window: int | None = 5,
        smoothing_poly: int = 2,
    ) -> None:
        self._log_freq = np.log10(np.asarray(freq))
        self._knot_log_freq = np.asarray(knots["knot_log_freq"])
        self._ghost_mask = np.asarray(knots["ghost_mask"]).astype(bool)
        self._components = knots["components"]
        self._lorentz_flat = np.asarray(knots["lorentz_flat"])
        self._n_lorentz = int(knots["n_lorentz"])
        self._smoothing_window = smoothing_window
        self._smoothing_poly = smoothing_poly

    @property
    def n_free(self) -> int:
        """Number of free (non-ghost) knots per component."""
        return int((~self._ghost_mask).sum())

    def __call__(self, freq_array: Any, params: Any) -> np.ndarray:
        """Evaluate the XYZ covariance for a free-parameter vector.

        Parameters
        ----------
        freq_array : ignored
            Accepted for interface compatibility; the grid is fixed at
            construction.
        params : (6 * n_free,) array
            Free knot values (log10 magnitude) concatenated in
            :data:`~lisa_noise.unmodelled.knots.COMPONENTS` order.

        Returns
        -------
        (Nf, 3, 3) complex array
            Real Hermitian covariance: auto-PSDs on the diagonal, signed
            cross-spectra off-diagonal (imaginary part zero).
        """
        params = np.asarray(params, dtype=float)
        free = ~self._ghost_mask
        n_free = int(free.sum())
        cov = np.zeros((len(self._log_freq), 3, 3), dtype=complex)

        for c, comp in enumerate(COMPONENTS):
            spec = self._components[comp]
            log10_value = np.array(spec["log10_value"], dtype=float)
            log10_value[free] = params[c * n_free : (c + 1) * n_free]

            # spline_plus_inverse_lorentzian works in natural log when log=True;
            # feed it ln-magnitude knot values and the fixed Lorentzian params.
            data = np.concatenate([log10_value * _LN10, self._lorentz_flat])
            min_val = 10.0 ** float(np.min(log10_value)) * 1e-2
            magnitude = np.exp(
                spline_plus_inverse_lorentzian(
                    self._log_freq,
                    data,
                    self._knot_log_freq,
                    self._n_lorentz,
                    min_val=min_val,
                    smoothing_window=self._smoothing_window,
                    smoothing_poly=self._smoothing_poly,
                    log=True,
                )
            )
            value = spec["sign"] * magnitude
            i, j = COMPONENT_INDEX[comp]
            cov[:, i, j] = value
            if i != j:
                cov[:, j, i] = value  # real Hermitian symmetry
        return cov


def model_from_result(
    result: "PipelineResult", frequency: np.ndarray
) -> UnmodelledNoiseModel:
    """Rebuild the :class:`UnmodelledNoiseModel` from a stored unmodelled result.

    Reconstructs the knot grid, per-component signs/ghost values, and fixed
    Lorentzians from ``result.extras``. The returned model can be evaluated on
    any parameter vector ordered as ``result.param_names``.
    """
    frequency = np.asarray(frequency)
    extras = result.extras
    comp_data = extras["components"]
    knots = {
        "knot_log_freq": np.asarray(extras["knot_log_freq"]),
        "ghost_mask": np.asarray(extras["ghost_mask"]).astype(bool),
        "lorentz_flat": np.asarray(extras["lorentz_flat"]),
        "n_lorentz": int(extras["n_lorentz"]),
        "components": {
            comp: {
                "log10_value": np.asarray(comp_data[comp]["log10_value"]),
                "sign": float(comp_data[comp]["sign"]),
            }
            for comp in COMPONENTS
        },
    }
    smoothing = extras.get("smoothing", {})
    return UnmodelledNoiseModel(
        frequency,
        knots,
        smoothing_window=smoothing.get("window", 5),
        smoothing_poly=int(smoothing.get("poly", 2)),
    )


def covariance_from_result(
    result: "PipelineResult", frequency: np.ndarray
) -> np.ndarray:
    """Rebuild the XYZ covariance from a stored unmodelled result at its MLE."""
    model = model_from_result(result, frequency)
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
