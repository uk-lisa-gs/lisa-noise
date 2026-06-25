# Licensed under an apache style license -- see LICENSE.md
"""JAX implementation of the unmodelled spline + inverted-Lorentzian model.

Numerically equivalent to :class:`~lisa_noise.unmodelled.compute_covariance.UnmodelledNoiseModel`
but fully traceable, so the whole ``params -> cov -> log_likelihood`` chain is
``jax.jit``-able and differentiable.

The expensive structure is fixed once the frequency grid and knots are known, so
it is precomputed at construction as two constant matrices:

* the cubic-spline design matrix ``B`` (``y(f) = B @ knot_values``), built by
  :func:`~lisa_noise.spline.spline_basis`; and
* the Savitzky-Golay smoothing matrix ``S`` (``smoothed = S @ y``), built by
  applying :func:`scipy.signal.savgol_filter` to the identity.

Evaluation is then elementwise ops + matmuls, ``vmap``-ed over the six
covariance components. The per-null "first-Lorentzian-wins" overlap rule of the
numpy version is reproduced statically with a cumulative-OR over the (fixed,
small) number of nulls, so no dynamic shapes or in-place mutation are needed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from lisa_noise.spline import spline_basis
from lisa_noise.unmodelled.compute_covariance import (
    COMPONENT_INDEX,
    COMPONENTS,
    _AUTO,
)

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult


class UnmodelledNoiseModelJax:
    """JAX spline + inverted-Lorentzian model of the XYZ noise covariance.

    Drop-in replacement for
    :class:`~lisa_noise.unmodelled.compute_covariance.UnmodelledNoiseModel`:
    same constructor signature, same parameter layout, same ``(Nf, 3, 3)``
    output, but returns a ``jax.numpy`` array and can be traced/differentiated.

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
        Taper width and Savitzky-Golay smoothing controls, matching the numpy
        model. ``smoothing_window=None`` disables smoothing.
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
        import jax

        jax.config.update("jax_enable_x64", True)

        from lisa_noise.spline import knots as place_knots

        self._freq = np.asarray(freq, dtype=float)
        self._knot_freq = place_knots(
            minimum, maximum, int(n_knots), ghost_knots=int(n_ghosts)
        )
        self.n_knot_total = len(self._knot_freq)
        self.n_lorentz = int(n_lorentz)
        self._alpha = float(alpha)
        self._smoothing_window = smoothing_window
        self._smoothing_poly = int(smoothing_poly)
        self.component_signs = np.array(
            [1.0 if c in _AUTO else -1.0 for c in COMPONENTS]
        )

        # ---- precompute the constant matrices (host / numpy, once) ----------
        import jax.numpy as jnp

        # Cubic-spline design matrix: base_log(f) = B @ knot_values. The numpy
        # model splines in linear frequency (knot *values* are log-magnitude,
        # but the x-axis is linear Hz), so log=False here.
        self._B = jnp.asarray(spline_basis(self._knot_freq, self._freq, log=False))

        # Savitzky-Golay is a linear filter, so applying it to the identity
        # columns yields a matrix S with S @ y == savgol_filter(y) exactly.
        if smoothing_window is not None:
            from scipy.signal import savgol_filter

            S = savgol_filter(
                np.eye(len(self._freq)),
                int(smoothing_window),
                self._smoothing_poly,
                axis=0,
            )
            self._S = jnp.asarray(S)
        else:
            self._S = None

        self._freq_j = jnp.asarray(self._freq)
        self._signs_j = jnp.asarray(self.component_signs)

        self._evaluate = jax.jit(self._build_evaluate())

    @property
    def n_per_component(self) -> int:
        """Free parameters per component: knot values plus 5 per null."""
        return self.n_knot_total + 5 * self.n_lorentz

    # ---- evaluation ----------------------------------------------------------

    def _build_evaluate(self):
        """Return the jittable ``params -> (Nf, 3, 3)`` function."""
        import jax
        import jax.numpy as jnp

        f = self._freq_j
        B = self._B
        S = self._S
        n_lorentz = self.n_lorentz
        n_knot_total = self.n_knot_total
        per = self.n_per_component
        alpha = self._alpha
        signs = self._signs_j

        def eval_component(block):
            """One covariance component -> (Nf,) log-magnitude, smoothed."""
            knot_vals = block[:n_knot_total]
            base_log = B @ knot_vals  # cubic spline in log-magnitude

            if n_lorentz == 0:
                # Match numpy model: no smoothing applied when there are no nulls.
                return base_log

            lor = block[n_knot_total:].reshape(n_lorentz, 5)
            min_val = jnp.exp(jnp.min(knot_vals)) * 1e-2
            baseline = jnp.exp(base_log)  # linear magnitude over full grid

            total_dip = jnp.zeros_like(f)
            cum_prev = jnp.zeros_like(f, dtype=bool)  # already-claimed points

            for i in range(n_lorentz):
                f0, Q, x_low, x_high, amplitude = (
                    lor[i, 0], lor[i, 1], lor[i, 2], lor[i, 3], lor[i, 4]
                )

                region = (f > x_low) & (f <= x_high)
                active = region & (~cum_prev)

                gamma = f0 / (2.0 * Q)
                denom = 1.0 + ((f - f0) / gamma) ** 2
                dip = amplitude * (baseline - min_val) / denom

                # Sine-squared taper at the band edges; falls back to 1 where
                # the transition width is non-positive (degenerate band).
                tw = (x_high - x_low) * alpha / 2.0
                tw_safe = jnp.where(tw > 0, tw, 1.0)
                rise = jnp.sin(0.5 * jnp.pi * (f - x_low) / tw_safe) ** 2
                fall = jnp.sin(0.5 * jnp.pi * (x_high - f) / tw_safe) ** 2
                window = jnp.ones_like(f)
                window = jnp.where(f < (x_low + tw_safe), rise, window)
                window = jnp.where(f > (x_high - tw_safe), fall, window)
                window = jnp.where(tw > 0, window, jnp.ones_like(f))

                total_dip = total_dip + jnp.where(active, dip * window, 0.0)
                cum_prev = cum_prev | region

            # Disjoint active regions => baseline - total_dip reproduces the
            # numpy in-place paint; untouched points keep the bare spline.
            base_log = jnp.log(baseline - total_dip)

            if S is not None:
                base_log = S @ base_log
            return base_log

        eval_all = jax.vmap(eval_component)  # over the 6 components

        def evaluate(params):
            blocks = jnp.asarray(params, dtype=jnp.float64).reshape(
                len(COMPONENTS), per
            )
            log_mag = eval_all(blocks)  # (6, Nf)
            values = signs[:, None] * jnp.exp(log_mag)  # (6, Nf)

            v = {comp: values[c] for c, comp in enumerate(COMPONENTS)}
            row0 = jnp.stack([v["xx"], v["xy"], v["xz"]], axis=-1)
            row1 = jnp.stack([v["xy"], v["yy"], v["yz"]], axis=-1)
            row2 = jnp.stack([v["xz"], v["yz"], v["zz"]], axis=-1)
            cov = jnp.stack([row0, row1, row2], axis=1)  # (Nf, 3, 3)
            return cov.astype(jnp.complex128)

        return evaluate

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """Evaluate the XYZ covariance for a free-parameter vector.

        ``freq_array`` is ignored (the model is bound to its construction grid),
        matching the numpy model's signature. Returns the ``(Nf, 3, 3)`` real
        Hermitian covariance as a ``jax.numpy`` array.
        """
        return self._evaluate(params)


def model_from_result_jax(
    result: "PipelineResult", frequency: np.ndarray
) -> UnmodelledNoiseModelJax:
    """Rebuild the JAX unmodelled model from a stored unmodelled result."""
    cfg = result.extras["model"]
    return UnmodelledNoiseModelJax(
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
