# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from lisa_noise.spline import knots as place_knots
from lisa_noise.spline import spline_plus_inverse_lorentzian

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult

# Component name → (row, col) in the 3x3 Hermitian XYZ covariance.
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


class UnmodelledNoiseModel:
    """Spline + inverted-Lorentzian model of the XYZ noise covariance.

    Each of the six independent covariance components (three auto-PSDs, three
    cross-spectra) is a :func:`~lisa_noise.spline.spline_plus_inverse_lorentzian`
    in real frequency: a cubic spline (knots placed by
    :func:`~lisa_noise.spline.knots`) plus ``n_lorentz`` inverted Lorentzians.
    Every parameter is fitted — the ``n_knots + n_ghosts`` knot values (in
    natural-log magnitude) and, per null,
    ``[f0, Q, x_low, x_high, amplitude]``. Priors are supplied by the pipeline;
    this class only evaluates.

    Bound to a fixed frequency grid, so ``__call__(freq_array, params)`` ignores
    ``freq_array`` and returns the ``(Nf, 3, 3)`` covariance.

    Parameters
    ----------
    freq : (Nf,) array
        Frequency grid in Hz (the data band).
    minimum, maximum : float
        Knot span in Hz passed to :func:`~lisa_noise.spline.knots`.
    n_knots, n_ghosts : int
        Number of in-band knots and ghost knots; all are fitted.
    n_lorentz : int
        Number of inverted Lorentzians per component.
    alpha, smoothing_window, smoothing_poly
        Passed through to :func:`~lisa_noise.spline.spline_plus_inverse_lorentzian`.
    """

    def __init__(
        self,
        freq: np.ndarray,
        minimum: float,
        maximum: float,
        n_knots: int = 10,
        n_ghosts: int = 6,
        n_lorentz: int = 3,
        alpha: float = 0.7,
        smoothing_window: int | None = 5,
        smoothing_poly: int = 2,
    ) -> None:
        self._freq = np.asarray(freq)
        self._knot_freq = place_knots(
            minimum, maximum, int(n_knots), ghost_knots=int(n_ghosts)
        )
        self.n_knot_total = len(self._knot_freq)  # in-band knots + ghosts
        self.n_lorentz = int(n_lorentz)
        self._alpha = float(alpha)
        self._smoothing_window = smoothing_window
        self._smoothing_poly = smoothing_poly
        # Auto-PSDs are positive; cross-spectra are modelled real and negative.
        self.component_signs = np.array(
            [1.0 if c in _AUTO else -1.0 for c in COMPONENTS]
        )

    @property
    def n_per_component(self) -> int:
        """Free parameters per component: knot values plus 5 per null."""
        return self.n_knot_total + 5 * self.n_lorentz

    def __call__(self, freq_array: Any, params: Any) -> np.ndarray:
        """Evaluate the XYZ covariance for a free-parameter vector.

        ``params`` is, per component in :data:`COMPONENTS` order, the
        ``n_knot_total`` natural-log magnitude knot values followed by
        ``[f0, Q, x_low, x_high, amplitude]`` for each null. Returns the ``(Nf, 3, 3)``
        real Hermitian covariance.
        """
        params = np.asarray(params, dtype=float)
        per = self.n_per_component
        cov = np.zeros((len(self._freq), 3, 3), dtype=complex)

        for c, comp in enumerate(COMPONENTS):
            block = params[c * per : (c + 1) * per]
            knot_vals = block[: self.n_knot_total]  # natural-log magnitude
            lorentz_flat = block[self.n_knot_total :]  # [f0,Q,x_low,x_high,amp]*n

            data = np.concatenate([knot_vals, lorentz_flat])
            min_val = math.exp(float(knot_vals.min())) * 1e-2
            magnitude = np.exp(
                spline_plus_inverse_lorentzian(
                    self._freq,
                    data,
                    self._knot_freq,
                    self.n_lorentz,
                    min_val=min_val,
                    smoothing_window=self._smoothing_window,
                    smoothing_poly=self._smoothing_poly,
                    alpha=self._alpha,
                    log=True,
                )
            )
            value = self.component_signs[c] * magnitude
            i, j = COMPONENT_INDEX[comp]
            cov[:, i, j] = value
            if i != j:
                cov[:, j, i] = value  # real Hermitian symmetry
        return cov


def model_from_result(
    result: "PipelineResult", frequency: np.ndarray
) -> UnmodelledNoiseModel:
    """Rebuild the :class:`UnmodelledNoiseModel` from a stored unmodelled result."""
    cfg = result.extras["model"]
    return UnmodelledNoiseModel(
        np.asarray(frequency),
        float(cfg["minimum"]),
        float(cfg["maximum"]),
        n_knots=int(cfg["n_knots"]),
        n_ghosts=int(cfg["n_ghosts"]),
        n_lorentz=int(cfg["n_lorentz"]),
        alpha=float(cfg["alpha"]),
        smoothing_window=cfg["smoothing_window"],
        smoothing_poly=int(cfg["smoothing_poly"]),
    )


def covariance_from_result(
    result: "PipelineResult", frequency: np.ndarray
) -> np.ndarray:
    """Rebuild the XYZ covariance from a stored unmodelled result at its MLE."""
    model = model_from_result(result, frequency)
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
