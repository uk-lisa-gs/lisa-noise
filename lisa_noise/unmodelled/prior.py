# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import numpy as np

from lisa_noise.unmodelled.compute_covariance import CHANNELS, CROSS


def welch_psd_estimate(data_xyz, delta_t, n_samples, n_average=12):
    """Welch-style per-channel PSD (variance-reduced periodogram), shape (Nf, 3)."""
    psd_fac = 2.0 * delta_t / n_samples
    periodogram = np.abs(np.asarray(data_xyz)) ** 2 * psd_fac
    kernel = np.ones(int(n_average)) / int(n_average)
    smooth = np.stack(
        [np.convolve(periodogram[:, c], kernel, mode="same") for c in range(3)], axis=1
    )
    return np.maximum(smooth, 1e-300)


def _interp_log_psd(knot_freq, freq, psd_xyz):
    """Natural-log PSD of each channel interpolated onto the knot frequencies."""
    log_knot = np.log10(knot_freq)
    log_freq = np.log10(np.asarray(freq))
    psd = np.asarray(psd_xyz)
    return np.stack(
        [np.interp(log_knot, log_freq, np.log(np.maximum(psd[:, c], 1e-300)))
         for c in range(3)]
    )


def build_bounds(
    model,
    asd_range,
    null_priors,
    welch_psd=None,
    freq=None,
    welch_factor=1000.0,
):
    """Box bounds, x0 and names for the unmodelled model.

    Diagonal knots are uniform over ``[2*log(asd_min), 2*log(asd_max)]``, or — if
    ``welch_psd`` is given — ``log(welch_psd) ± log(welch_factor)`` centred on the
    data. Cross real/imag knots are uniform ``±asd_max²`` (started at zero).
    ``null_priors`` is one ``{f0, q, amplitude}`` block per null (applied to every
    channel). Returns ``((lb, ub), x0, names)``.
    """
    nk = model.n_knot_total
    asd_min, asd_max = asd_range
    psd_lo, psd_hi = 2.0 * np.log(asd_min), 2.0 * np.log(asd_max)
    cross_max = float(np.exp(psd_hi))

    lb, ub, x0, names = [], [], [], []

    # diagonal auto-PSD knots
    if welch_psd is not None:
        log_psd = _interp_log_psd(model._knot_freq, freq, welch_psd)
        half = np.log(welch_factor)
        for c in range(3):
            lb.append(log_psd[c] - half)
            ub.append(log_psd[c] + half)
            x0.append(log_psd[c])
    else:
        for _ in range(3):
            lb.append(np.full(nk, psd_lo))
            ub.append(np.full(nk, psd_hi))
            x0.append(np.full(nk, 0.5 * (psd_lo + psd_hi)))
    for ch in CHANNELS:
        names += [f"{ch}{ch}_{i}" for i in range(nk)]

    # cross-spectrum real then imag knots (started at zero)
    for part in ("re", "im"):
        for (i, j) in CROSS:
            lb.append(np.full(nk, -cross_max))
            ub.append(np.full(nk, cross_max))
            x0.append(np.zeros(nk))
            names += [f"{CHANNELS[i]}{CHANNELS[j]}_{part}_{k}" for k in range(nk)]

    # per-channel nulls: one prior block per null (its own f0/Q/amplitude range)
    for ch in CHANNELS:
        for k, null in enumerate(null_priors):
            f0r, qr, ar = null["f0"], null["q"], null["amplitude"]
            lb.append(np.array([f0r[0], qr[0], ar[0]]))
            ub.append(np.array([f0r[1], qr[1], ar[1]]))
            x0.append(
                np.array([np.mean(f0r), np.mean(qr), np.mean(ar)])
            )
            names += [f"{ch}_null{k}_f0", f"{ch}_null{k}_Q", f"{ch}_null{k}_amp"]

    return (np.concatenate(lb), np.concatenate(ub)), np.concatenate(x0), names
