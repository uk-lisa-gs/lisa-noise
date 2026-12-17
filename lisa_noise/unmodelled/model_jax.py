# Licensed under an apache style license -- see LICENSE.md
"""JAX version of :class:`lisa_noise.unmodelled.model.NoiseModel`. Needs float64."""

import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_coeffs

from lisa_noise.unmodelled.model import NoiseModel


class JaxNoiseModel(NoiseModel):
    """The unmodelled noise model in JAX, on a fixed frequency grid

    Parameters
    ----------
    settings: dict
        as for :class:`lisa_noise.unmodelled.model.NoiseModel`
    freq: np.ndarray
        evenly spaced frequencies; the ``freq`` argument of the methods is ignored
    """

    def __init__(self, settings, freq):
        super().__init__(settings)
        freq = np.asarray(freq, dtype=float)
        knots = np.asarray(self.knots, dtype=float)
        interval = np.clip(
            np.searchsorted(knots, freq, side="right") - 1, 0, len(knots) - 2
        )
        width = np.diff(knots)
        self.freq_grid = jnp.asarray(freq)
        self._interval = jnp.asarray(interval)
        self._width = jnp.asarray(width[interval])
        self._position = jnp.asarray((freq - knots[interval]) / width[interval])
        self._knot_spacing = jnp.asarray(width)
        self._smoothing = self._smoothing_matrices(freq)

    def _smoothing_matrices(self, freq):
        """Coefficients of the Savitzky-Golay filter, and the polynomial fits
        SciPy uses for the first and last half window"""
        window = self._smoothing_window(freq)
        if window is None:
            return None
        poly = int(self.lorentzian["smoothing_poly"])
        half = window // 2
        fit = np.linalg.pinv(np.vander(np.arange(window), poly + 1))
        start = np.vander(np.arange(half), poly + 1) @ fit
        end = np.vander(np.arange(window - half, window), poly + 1) @ fit
        coeffs = savgol_coeffs(window, poly)
        return window, jnp.asarray(coeffs), jnp.asarray(start), jnp.asarray(end)

    def _smooth(self, y):
        """Savitzky-Golay filter, as ``scipy.signal.savgol_filter`` with mode="interp" """
        window, coeffs, start, end = self._smoothing
        return jnp.concatenate(
            [
                start @ y[:window],
                jnp.convolve(y, coeffs, mode="valid"),
                end @ y[-window:],
            ]
        )

    def _akima(self, values):
        """Akima spline through the knots, as ``scipy.interpolate.Akima1DInterpolator``"""
        m = jnp.diff(values) / self._knot_spacing
        # two extra slopes at either end
        mm = 2 * m[0] - m[1]
        mmm = 2 * mm - m[0]
        mp = 2 * m[-1] - m[-2]
        mpp = 2 * mp - m[-1]
        m = jnp.concatenate([jnp.stack([mmm, mm]), m, jnp.stack([mp, mpp])])
        dm = jnp.abs(jnp.diff(m))
        f1, f2 = dm[2:], dm[:-2]
        f12 = f1 + f2
        weighted = f12 > 1e-9 * jnp.max(f12)
        slope = jnp.where(
            weighted,
            (f1 * m[1:-2] + f2 * m[2:-1]) / jnp.where(weighted, f12, 1.0),
            0.5 * (m[3:] + m[:-3]),
        )

        # cubic Hermite polynomial on each interval
        k, h, s = self._interval, self._width, self._position
        s2 = s * s
        s3 = s2 * s
        return (
            (2 * s3 - 3 * s2 + 1) * values[k]
            + (s3 - 2 * s2 + s) * h * slope[k]
            + (-2 * s3 + 3 * s2) * values[k + 1]
            + (s3 - s2) * h * slope[k + 1]
        )

    def psd(self, freq, params):
        """PSD of one channel, as :meth:`NoiseModel.psd`"""
        params = jnp.asarray(params)
        n_spline = len(self.knots)
        log_psd = self._akima(params[:n_spline])
        if self.n_lorentz == 0:
            return jnp.exp(log_psd)

        options = self.lorentzian
        min_val = float(options["min_val"])
        quartic_freq = float(options["quartic_freq"])
        quartic_tol = float(options["quartic_tol"])
        alpha = 0.5
        x = jnp.asarray(self.freq_grid)
        lorentzians = params[n_spline:].reshape(self.n_lorentz, 4)

        processed = jnp.zeros(x.shape, dtype=bool)
        for i in range(self.n_lorentz):
            f0, Q, low, high = lorentzians[i]
            # the first Lorentzian wins where two overlap
            active = (x > low) & (x <= high) & ~processed
            baseline = jnp.exp(log_psd)
            gamma = f0 / (2 * Q)
            u = ((x - f0) / gamma) ** 2
            quartic = jnp.abs(f0 - quartic_freq) <= quartic_tol
            dip = (baseline - min_val) / (1 + jnp.where(quartic, u * u, u))

            # sine-squared taper over alpha / 2 of the width at either end
            transition = (high - low) * alpha / 2.0
            tapered = transition > 0
            safe = jnp.where(tapered, transition, 1.0)
            rise = jnp.sin(0.5 * jnp.pi * jnp.clip((x - low) / safe, 0.0, 1.0)) ** 2
            fall = jnp.sin(0.5 * jnp.pi * jnp.clip((high - x) / safe, 0.0, 1.0)) ** 2
            dip = dip * jnp.where(tapered, rise * fall, 1.0)

            log_psd = jnp.where(active, jnp.log(baseline - dip), log_psd)
            processed = processed | active

        if self._smoothing is not None:
            log_psd = self._smooth(log_psd)
        return jnp.exp(log_psd)

    def coherency(self, freq, params):
        """Complex coherency of one pair, as :meth:`NoiseModel.coherency`"""
        params = jnp.asarray(params)
        n_spline = len(self.knots)
        g_re = self._akima(params[:n_spline])
        g_im = self._akima(params[n_spline:])
        r2 = g_re**2 + g_im**2
        # the gradient of sqrt is infinite at zero, so avoid evaluating it there
        nonzero = r2 > 1e-24
        r = jnp.sqrt(jnp.where(nonzero, r2, 1.0))
        scale = jnp.where(nonzero, jnp.tanh(r) / r, 1.0)
        return (g_re + 1j * g_im) * scale

    def split(self, params):
        """Split the parameters of the full model by channel and by pair"""
        params = jnp.asarray(params)
        n_autos = 3 * self.n_auto
        autos = params[:n_autos].reshape(3, self.n_auto)
        crosses = params[n_autos:].reshape(3, self.n_cross)
        names = [a + b for i, a in enumerate(self.basis) for b in self.basis[i + 1 :]]
        return dict(zip(self.basis, autos)), dict(zip(names, crosses))

    def covariance(self, freq, params):
        """Full covariance, shape (N_f, 3, 3), as :meth:`NoiseModel.covariance`"""
        autos, crosses = self.split(params)
        psd = [self.psd(freq, p) for p in autos.values()]
        rho = [self.coherency(freq, p) for p in crosses.values()]
        s01 = jnp.sqrt(psd[0] * psd[1]) * rho[0]
        s02 = jnp.sqrt(psd[0] * psd[2]) * rho[1]
        s12 = jnp.sqrt(psd[1] * psd[2]) * rho[2]
        rows = [
            [psd[0] + 0j, s01, s02],
            [jnp.conj(s01), psd[1] + 0j, s12],
            [jnp.conj(s02), jnp.conj(s12), psd[2] + 0j],
        ]
        return jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)
