# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

from functools import partial

import numpy as np

from lisa_noise.spline import knots as place_knots
from lisa_noise.spline import spline_basis

CHANNELS = ("X", "Y", "Z")
CROSS = ((0, 1), (1, 2), (0, 2))  # off-diagonal (row, col): XY, YZ, XZ


def _channel_notch(frequency, channel_nulls, n_lorentz, xp):
    """Multiplicative inverted-Lorentzian null comb for one channel."""
    notch = xp.ones_like(frequency)
    for k in range(n_lorentz):
        f0, quality, amplitude = (
            channel_nulls[k, 0],
            channel_nulls[k, 1],
            channel_nulls[k, 2],
        )
        gamma = f0 / (2.0 * quality)
        notch = notch * (1.0 - amplitude / (1.0 + ((frequency - f0) / gamma) ** 2))
    return notch


def evaluate_covariance(params, basis, frequency, n_knot_total, n_lorentz, xp):
    """Build the (Nf, 3, 3) Hermitian covariance from a flat parameter vector.

    Layout: 3 diagonal log-PSD knot blocks, 3 cross real blocks, 3 cross imag
    blocks, then 3 per-channel (f0, Q, amplitude) null combs. ``xp`` is numpy or
    jax.numpy. Each cross-spectrum gets the product of its two channels' nulls.
    """
    nk = n_knot_total
    diag = params[: 3 * nk].reshape(3, nk)
    cross_re = params[3 * nk : 6 * nk].reshape(3, nk)
    cross_im = params[6 * nk : 9 * nk].reshape(3, nk)
    nulls = params[9 * nk :].reshape(3, n_lorentz, 3)

    notch = [_channel_notch(frequency, nulls[c], n_lorentz, xp) for c in range(3)]
    auto = [xp.exp(basis @ diag[c]) * notch[c] for c in range(3)]
    cross = [
        (basis @ cross_re[k] + 1j * (basis @ cross_im[k])) * notch[i] * notch[j]
        for k, (i, j) in enumerate(CROSS)
    ]
    c01, c12, c02 = cross
    row0 = xp.stack([auto[0] + 0j, c01, c02], axis=-1)
    row1 = xp.stack([xp.conj(c01), auto[1] + 0j, c12], axis=-1)
    row2 = xp.stack([xp.conj(c02), xp.conj(c12), auto[2] + 0j], axis=-1)
    return xp.stack([row0, row1, row2], axis=1)


class UnmodelledNoiseModel:
    """XYZ covariance: diagonal auto-PSD splines, complex off-diagonal splines,
    and one inverted-Lorentzian null comb per channel."""

    def __init__(
        self, freq, minimum, maximum, n_knots=10, n_ghosts=6, n_lorentz=3, **_ignored
    ):
        self._freq = np.asarray(freq, dtype=float)
        self._knot_freq = place_knots(
            minimum, maximum, int(n_knots), ghost_knots=int(n_ghosts)
        )
        self.n_knot_total = len(self._knot_freq)
        self.n_lorentz = int(n_lorentz)
        self._B = spline_basis(self._knot_freq, self._freq, log=False)

    @property
    def n_params(self):
        return 9 * self.n_knot_total + 3 * self.n_lorentz * 3

    def __call__(self, freq_array, params):
        return evaluate_covariance(
            np.asarray(params, dtype=float),
            self._B,
            self._freq,
            self.n_knot_total,
            self.n_lorentz,
            np,
        )


class UnmodelledNoiseModelJax(UnmodelledNoiseModel):
    """JAX version of :class:`UnmodelledNoiseModel`: same model, jit-compiled."""

    def __init__(
        self, freq, minimum, maximum, n_knots=10, n_ghosts=6, n_lorentz=3, **_ignored
    ):
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        super().__init__(
            freq, minimum, maximum, n_knots=n_knots, n_ghosts=n_ghosts,
            n_lorentz=n_lorentz,
        )
        self._B = jnp.asarray(self._B)
        self._evaluate = jax.jit(
            partial(
                evaluate_covariance,
                basis=self._B,
                frequency=jnp.asarray(self._freq),
                n_knot_total=self.n_knot_total,
                n_lorentz=self.n_lorentz,
                xp=jnp,
            )
        )

    def __call__(self, freq_array, params):
        import jax.numpy as jnp

        return self._evaluate(jnp.asarray(params))


def model_from_result(result, frequency):
    """Rebuild the model from a stored unmodelled result."""
    cfg = result.extras["model"]
    return UnmodelledNoiseModel(
        np.asarray(frequency),
        float(cfg["minimum"]),
        float(cfg["maximum"]),
        n_knots=int(cfg["n_knots"]),
        n_ghosts=int(cfg["n_ghosts"]),
        n_lorentz=int(cfg["n_lorentz"]),
    )


def covariance_from_result(result, frequency):
    """Rebuild the XYZ covariance from a stored result at its MLE."""
    model = model_from_result(result, frequency)
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
