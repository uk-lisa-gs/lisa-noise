# Licensed under an apache style license -- see LICENSE.md
"""Unmodelled noise: ``S_ii = exp(spline + Lorentzian dips)`` and
``S_ij = sqrt(S_ii S_jj) rho_ij``, with ``rho_ij`` two splines mapped into the unit disk.
"""

from itertools import combinations
from pathlib import Path

import numpy as np

from lisa_noise.io.read import read_inference_result
from lisa_noise.spline import knots, spline, spline_plus_inverse_lorentzian

# Outermost ghost knots in Hz
GHOST_RANGE = (1e-6, 1.0)

# Uniform priors of (f0, Q, f_low, f_high) for each Lorentzian, at 30, 60, 90 mHz
LORENTZIAN_PRIORS = [
    [(2e-2, 4e-2), (10, 20), (1e-2, 3e-2), (3e-2, 5e-2)],
    [(5e-2, 7e-2), (0.1, 30), (4e-2, 6e-2), (6e-2, 8e-2)],
    [(8e-2, 1e-1), (10, 20), (7e-2, 9e-2), (9e-2, 1e-1)],
]

# The coherency splines start within +/- this value, i.e. close to zero
# coherency. Started from the full prior, almost no set of three independent
# coherencies gives a positive-definite covariance.
COHERENCY_START = 0.1


def pairs(basis):
    """Names of the cross terms of a basis, e.g. AE, AT and ET for AET"""
    return [a + b for a, b in combinations(basis, 2)]


class NoiseModel:
    """The unmodelled noise model

    Parameters
    ----------
    settings: dict
        the basis, science_band, n_knots, n_ghost, n_lorentz and lorentzian
        entries of the unmodelled section of the config
    """

    def __init__(self, settings):
        band = settings["science_band"]
        self.basis = str(settings["basis"])
        self.knots = knots(
            float(band["f_min"]),
            float(band["f_max"]),
            int(settings["n_knots"]),
            ghost_knots=int(settings["n_ghost"]),
            ghost_minimum=GHOST_RANGE[0],
            ghost_maximum=GHOST_RANGE[1],
        )
        self.n_half_ghost = int(settings["n_ghost"]) // 2
        self.n_lorentz = int(settings["n_lorentz"])
        self.lorentzian = settings["lorentzian"]
        self.n_auto = len(self.knots) + 4 * self.n_lorentz
        self.n_cross = 2 * len(self.knots)

    def psd(self, freq, params):
        """PSD of one channel. freq must be evenly spaced, for the smoothing"""
        options = self.lorentzian
        return np.exp(
            spline_plus_inverse_lorentzian(
                freq,
                params,
                self.knots,
                self.n_lorentz,
                kind="akima",
                min_val=float(options["min_val"]),
                smoothing_window=self._smoothing_window(freq),
                smoothing_poly=int(options["smoothing_poly"]),
                alpha=0.5,
                quartic_freq=float(options["quartic_freq"]),
                quartic_tol=float(options["quartic_tol"]),
            )
        )

    def _smoothing_window(self, freq):
        """Convert the smoothing width from Hz to an odd number of bins"""
        width = self.lorentzian["smoothing_width"]
        if width is None:
            return None
        n_bins = int(round(float(width) / (freq[1] - freq[0])))
        return max(n_bins, int(self.lorentzian["smoothing_poly"]) + 2) | 1

    def coherency(self, freq, params):
        """Complex coherency of one pair, with modulus below 1"""
        g_re, g_im = (
            spline(freq, part, self.knots, kind="akima")
            for part in np.split(np.asarray(params), 2)
        )
        r = np.hypot(g_re, g_im)
        scale = np.where(r > 1e-12, np.tanh(r) / np.maximum(r, 1e-12), 1.0)
        return (g_re + 1j * g_im) * scale

    def split(self, params):
        """Split the parameters of the full model by channel and by pair"""
        params = np.asarray(params)
        n_autos = 3 * self.n_auto
        autos = params[:n_autos].reshape(3, self.n_auto)
        crosses = params[n_autos:].reshape(3, self.n_cross)
        return dict(zip(self.basis, autos)), dict(zip(pairs(self.basis), crosses))

    def covariance(self, freq, params):
        """Full covariance, shape (N_f, 3, 3); not always positive definite"""
        autos, crosses = self.split(params)
        psds = [self.psd(freq, p) for p in autos.values()]
        cov = np.zeros((len(freq), 3, 3), dtype=complex)
        for i, psd in enumerate(psds):
            cov[:, i, i] = psd
        for (i, j), p in zip(combinations(range(3), 2), crosses.values()):
            cov[:, i, j] = np.sqrt(psds[i] * psds[j]) * self.coherency(freq, p)
            cov[:, j, i] = np.conj(cov[:, i, j])
        return cov

    def build_priors(self, priors, part=None):
        """Names, bounds and starting box of the parameters

        Parameters
        ----------
        priors: dict
            the unmodelled.priors section of the config
        part: str, optional
            a channel or a pair. Default None, the parameters of the full model

        Returns
        -------
        tuple
            list of names, (lower, upper) prior bounds and (lower, upper) bounds
            of the starting points
        """
        terms = [part] if part else [*self.basis, *pairs(self.basis)]
        names, bounds, start = [], [], []
        for term in terms:
            if len(term) == 1:
                term_names, term_bounds = self._auto_priors(term, priors)
                term_start = term_bounds
            else:
                term_names = [
                    f"{term}_{component}_knot{k}"
                    for component in ("re", "im")
                    for k in range(len(self.knots))
                ]
                term_bounds = [tuple(priors["coherency"])] * self.n_cross
                term_start = [
                    (max(low, -COHERENCY_START), min(high, COHERENCY_START))
                    for low, high in term_bounds
                ]
            names += term_names
            bounds += term_bounds
            start += term_start
        lower, upper = np.array(bounds, dtype=float).T
        start_lower, start_upper = np.array(start, dtype=float).T
        return names, (lower, upper), (start_lower, start_upper)

    def _auto_priors(self, channel, priors):
        """Names and bounds of the parameters of one auto-PSD"""
        ghosts = [tuple(np.log(priors["log_psd_ghost"]))] * self.n_half_ghost
        n_real = len(self.knots) - 2 * self.n_half_ghost
        bounds = ghosts + [tuple(np.log(priors["log_psd"]))] * n_real + ghosts
        names = [f"{channel}_knot{k}" for k in range(len(self.knots))]
        for i, lorentzian in enumerate(LORENTZIAN_PRIORS[: self.n_lorentz]):
            names += [f"{channel}_lor{i}_{p}" for p in ("f0", "Q", "f_low", "f_high")]
            bounds += lorentzian
        return names, bounds


def _draw(path, n_draws, seed=0):
    """Random posterior samples from a result file, or its best fit for an MLE run"""
    result = read_inference_result(str(path))
    samples = result.samples
    if samples is None:
        samples = np.array([[result.mle[name] for name in result.param_names]])
    n_draws = min(int(n_draws), len(samples))
    rng = np.random.default_rng(seed)
    inds = rng.choice(len(samples), size=n_draws, replace=False)
    return NoiseModel(result.extras["settings"]), samples[inds], result.extras


def median_psd(path, freq, n_draws=1000):
    """Posterior-median PSD of a channel, from the result file of its fit

    Parameters
    ----------
    path: str
        result file of a fit of a single channel (blocked: true)
    freq: np.ndarray
        evenly spaced frequencies to evaluate the PSD at
    n_draws: int, optional
        number of posterior samples the median is taken over
    """
    model, samples, _ = _draw(path, n_draws)
    psds = np.array([model.psd(freq, sample) for sample in samples])
    return np.median(psds, axis=0, overwrite_input=True)


def generate_psds(
    result_dir, cross_dir=None, segment=0, freq=None, n_draws=1000, seed=0
):
    """Posterior realisations of the PSDs, and of the cross terms if fitted

    Parameters
    ----------
    result_dir: str
        output directory of a blocked or full run
    cross_dir: str, optional
        output directory of the cross-term run based on result_dir
    segment: int, optional
        index of the segment
    freq: np.ndarray, optional
        evenly spaced frequencies. Default: those of the data in the science band
    n_draws: int, optional
        number of posterior samples to use
    seed: int, optional
        seed used to pick the samples

    Returns
    -------
    dict
        freq, psd (keyed by channel), coherency and csd (keyed by pair), each
        array of shape (n_draws, N_f)
    """
    result_dir = Path(result_dir)
    output = {"freq": freq, "psd": {}, "coherency": {}, "csd": {}}

    full = result_dir / f"segment_{segment}.h5"
    if full.exists():
        model, samples, extras = _draw(full, n_draws, seed)
        freq = output["freq"] = _data_frequencies(extras) if freq is None else freq
        split = [model.split(sample) for sample in samples]
        for c in model.basis:
            output["psd"][c] = np.array([model.psd(freq, a[c]) for a, _ in split])
        for pair in pairs(model.basis):
            rho = np.array([model.coherency(freq, x[pair]) for _, x in split])
            psd_i, psd_j = (output["psd"][c] for c in pair)
            output["coherency"][pair] = rho
            output["csd"][pair] = np.sqrt(psd_i * psd_j) * rho
        return output

    channel_files = sorted(result_dir.glob(f"segment_{segment}_?.h5"))
    if not channel_files:
        raise FileNotFoundError(f"No results for segment {segment} in {result_dir}.")
    for path in channel_files:
        model, samples, extras = _draw(path, n_draws, seed)
        freq = output["freq"] = _data_frequencies(extras) if freq is None else freq
        output["psd"][extras["part"]] = np.array([model.psd(freq, s) for s in samples])

    if cross_dir is not None:
        for path in sorted(Path(cross_dir).glob(f"segment_{segment}_??.h5")):
            model, samples, extras = _draw(path, n_draws, seed)
            pair = extras["part"]
            psd_i, psd_j = (
                median_psd(
                    result_dir / f"segment_{segment}_{c}.h5",
                    freq,
                    extras["n_psd_draws"],
                )
                for c in pair
            )
            rho = np.array([model.coherency(freq, s) for s in samples])
            output["coherency"][pair] = rho
            output["csd"][pair] = np.sqrt(psd_i * psd_j) * rho
    return output


def _data_frequencies(extras):
    """Frequencies of the Fourier-transformed data inside the science band"""
    band = extras["settings"]["science_band"]
    freq = np.fft.rfftfreq(int(extras["n_samples"]), d=float(extras["delta_t"]))
    return freq[(freq >= band["f_min"]) & (freq <= band["f_max"])]
