# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

from functools import partial

import numpy as np

from lisa_noise.spline import knots as place_knots
from lisa_noise.spline import spline_basis

CHANNELS = ("X", "Y", "Z")
CROSS = ((0, 1), (1, 2), (0, 2))     # off-diagonal (row, col): XY, YZ, XZ
CHOL_OFF = ((1, 0), (2, 0), (2, 1))  # lower-triangle entries of the Cholesky factor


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



def lorentz_nulls(params, frequency, n_spline, n_lorentz, xp):
    """Per-channel inverted-Lorentzian combs. Tail (after the ``n_spline`` spline
    params): 3 × n_lorentz × (f0, Q, amp)."""
    null_p = params[n_spline:].reshape(3, n_lorentz, 3)
    diag_factor = [_channel_notch(frequency, null_p[c], n_lorentz, xp) for c in range(3)]
    return diag_factor, 1.0


def trig_nulls(params, frequency, n_spline, n_lorentz, xp):
    """Single floating null frequency ``f*`` (tail: f*). ``sin²`` envelope on the
    auto-PSDs (zero at ``f = n·f*``) and a ``cos(θ/2)`` cross factor — the cross
    carries cos(2πfL) vs the auto's null envelope, and θ/2 = 2πfL when f* = 1/(4L)."""
    theta = xp.pi * frequency / params[n_spline]
    envelope = xp.abs(xp.sin(theta))
    return [envelope, envelope, envelope], 1.0#xp.cos(0.5 * theta)


NULL_FUNCS = {"lorentzian": lorentz_nulls, "trig": trig_nulls}


def evaluate_covariance(
    params, basis, frequency, n_knot_total, xp, n_lorentz=0, null_fn=lorentz_nulls,
    fit_imag=True,
):
    """Direct (Nf, 3, 3) Hermitian covariance — the entries are ``C`` itself.

    Parameters
    ----------
    params : array
        Flat vector: 3 log-PSD diagonal blocks, 3 cross-real (+ 3 cross-imag when
        ``fit_imag``), then the null tail read by ``null_fn``.
    basis : (Nf, n_knot_total) array
        Cubic-spline design matrix (``y(f) = basis @ knots``).
    frequency : (Nf,) array
        Frequency grid.
    n_knot_total : int
        Knots per spline.
    xp : module
        Array backend (numpy or jax.numpy).
    n_lorentz : int, optional
        Lorentzian nulls per channel (used by :func:`lorentz_nulls`).
    null_fn : callable, optional
        Null model, :func:`lorentz_nulls` (default) or :func:`trig_nulls`.
    fit_imag : bool, optional
        If False, cross-spectra are real and the imag knot block is dropped.
    """
    nk = n_knot_total
    diag = params[: 3 * nk].reshape(3, nk)
    cross_re = params[3 * nk : 6 * nk].reshape(3, nk)
    n_spline = 9 * nk if fit_imag else 6 * nk
    cross_im = params[6 * nk : 9 * nk].reshape(3, nk) if fit_imag else None
    diag_factor, cross_factor = null_fn(params, frequency, n_spline, n_lorentz, xp)

    # diag_factor is an amplitude transfer: squared on the auto, product on the cross.
    auto = [xp.exp(basis @ diag[c]) * diag_factor[c] ** 2 for c in range(3)]
    cross = [
        ((basis @ cross_re[k]) + (1j * (basis @ cross_im[k]) if fit_imag else 0.0))
        * diag_factor[i] * diag_factor[j] * cross_factor
        for k, (i, j) in enumerate(CROSS)
    ]
    c01, c12, c02 = cross
    row0 = xp.stack([auto[0] + 0j, c01, c02], axis=-1)
    row1 = xp.stack([xp.conj(c01), auto[1] + 0j, c12], axis=-1)
    row2 = xp.stack([xp.conj(c02), xp.conj(c12), auto[2] + 0j], axis=-1)
    return xp.stack([row0, row1, row2], axis=1)


def evaluate_cholesky_covariance(
    params, basis, frequency, n_knot_total, xp, n_lorentz=0, null_fn=lorentz_nulls,
    fit_imag=True,
):
    """Positive-definite (Nf, 3, 3) covariance ``C = L L†`` (entries define ``L``).

    Same parameters as :func:`evaluate_covariance`. The diagonal of the lower-
    triangular factor ``L`` is ``exp(spline)`` (a per-channel ASD) and each
    off-diagonal is a dimensionless (real + imag) weight times its row's diagonal
    scale, so ``C`` is positive-definite for any parameters. When ``fit_imag`` is
    False the off-diagonal weights are purely real and the imag knot block is
    dropped from ``params``.
    """
    nk = n_knot_total
    diag = params[: 3 * nk].reshape(3, nk)
    off_re = params[3 * nk : 6 * nk].reshape(3, nk)
    n_spline = 9 * nk if fit_imag else 6 * nk
    off_im = params[6 * nk : 9 * nk].reshape(3, nk) if fit_imag else None
    diag_factor, cross_factor = null_fn(params, frequency, n_spline, n_lorentz, xp)

    scale = [xp.exp(basis @ diag[c]) * diag_factor[c] for c in range(3)]
    off = {}
    for k, (i, j) in enumerate(CHOL_OFF):
        weight = (
            (basis @ off_re[k]) + (1j * (basis @ off_im[k]) if fit_imag else 0.0)
        ) * cross_factor
        off[(i, j)] = weight * scale[i]
    z = xp.zeros_like(frequency) + 0j
    row0 = xp.stack([scale[0] + 0j, z, z], axis=-1)
    row1 = xp.stack([off[(1, 0)], scale[1] + 0j, z], axis=-1)
    row2 = xp.stack([off[(2, 0)], off[(2, 1)], scale[2] + 0j], axis=-1)
    L = xp.stack([row0, row1, row2], axis=1)
    return xp.einsum("fik,fjk->fij", L, xp.conj(L))  # L L†


class UnmodelledNoiseModel:
    """XYZ covariance: diagonal auto-PSD splines, complex off-diagonal splines,
    and one inverted-Lorentzian null comb per channel."""

    _evaluate_fn = staticmethod(evaluate_covariance)

    def __init__(
        self, freq, minimum, maximum, n_knots=10, n_ghosts=6, n_lorentz=3,
        nulls="lorentzian", fit_imag=True, **_ignored
    ):
        """
        Parameters
        ----------
        freq : (Nf,) array
            Frequency grid the covariance is evaluated on.
        minimum, maximum : float
            Frequency span of the in-band spline knots (Hz).
        n_knots, n_ghosts : int
            In-band knots and ghost knots placed outside ``[minimum, maximum]``.
        n_lorentz : int
            Lorentzian nulls per channel (``nulls='lorentzian'``).
        nulls : {'lorentzian', 'trig'}
            Null model applied to the auto/cross terms.
        fit_imag : bool
            If False, cross-spectra are real (imag knot block dropped).
        """
        if nulls not in NULL_FUNCS:
            raise ValueError(f"Unknown nulls {nulls!r}; available: {list(NULL_FUNCS)}")
        self._freq = np.asarray(freq, dtype=float)
        self._knot_freq = place_knots(
            minimum, maximum, int(n_knots), ghost_knots=int(n_ghosts)
        )
        self.n_knot_total = len(self._knot_freq)
        self.n_lorentz = int(n_lorentz)
        self._nulls = nulls
        self._fit_imag = bool(fit_imag)
        # static args passed to _evaluate_fn
        self._eval_kwargs = {"null_fn": NULL_FUNCS[nulls], "fit_imag": self._fit_imag}
        self._B = spline_basis(self._knot_freq, self._freq, log=True)

    @property
    def n_params(self):
        per_null = 1 if self._nulls == "trig" else 3 * self.n_lorentz * 3
        n_cross_blocks = 6 if self._fit_imag else 3  # 3 real (+ 3 imag if fitted)
        return (3 + n_cross_blocks) * self.n_knot_total + per_null

    def __call__(self, freq_array, params):
        return self._evaluate_fn(
            np.asarray(params, dtype=float),
            self._B,
            self._freq,
            self.n_knot_total,
            np,
            n_lorentz=self.n_lorentz,
            **self._eval_kwargs,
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
            n_lorentz=n_lorentz, **_ignored,
        )
        self._B = jnp.asarray(self._B)
        self._evaluate = jax.jit(
            partial(
                self._evaluate_fn,
                basis=self._B,
                frequency=jnp.asarray(self._freq),
                n_knot_total=self.n_knot_total,
                n_lorentz=self.n_lorentz,
                xp=jnp,
                **self._eval_kwargs,
            )
        )

    def __call__(self, freq_array, params):
        import jax.numpy as jnp

        return self._evaluate(jnp.asarray(params))


class UnmodelledCholeskyModel(UnmodelledNoiseModel):
    """Positive-definite XYZ covariance via a Cholesky factor (``C = L L†``).

    Entries define a lower-triangular ``L`` (see
    :func:`evaluate_cholesky_covariance`), so the covariance is PD for any
    parameters. ``nulls='lorentzian'`` (default) or ``nulls='trig'``."""

    _evaluate_fn = staticmethod(evaluate_cholesky_covariance)


class UnmodelledCholeskyModelJax(UnmodelledNoiseModelJax):
    """JAX version of :class:`UnmodelledCholeskyModel`."""

    _evaluate_fn = staticmethod(evaluate_cholesky_covariance)


def model_from_result(result, frequency):
    """Rebuild the model from a stored unmodelled result (direct or cholesky)."""
    cfg = result.extras["model"]
    cls = (
        UnmodelledCholeskyModel
        if cfg.get("variant") == "cholesky"
        else UnmodelledNoiseModel
    )
    return cls(
        np.asarray(frequency),
        float(cfg["minimum"]),
        float(cfg["maximum"]),
        n_knots=int(cfg["n_knots"]),
        n_ghosts=int(cfg["n_ghosts"]),
        n_lorentz=int(cfg["n_lorentz"]),
        nulls=cfg.get("nulls", "lorentzian"),
        fit_imag=bool(cfg.get("fit_imag", True)),
    )


def covariance_from_result(result, frequency):
    """Rebuild the XYZ covariance from a stored result at its MLE."""
    model = model_from_result(result, frequency)
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
