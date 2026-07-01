# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import numpy as np

from lisa_noise.unmodelled.compute_covariance import CHANNELS, CHOL_OFF, CROSS


def smooth_psd_estimate(data_xyz, delta_t, n_samples, n_average=12):
    """Per-channel PSD: single-segment periodogram, moving-average smoothed, (Nf, 3)."""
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


def _diagonal_blocks(
    model, asd_range, welch_psd, freq, welch_factor, nulls, f_star_range, *, log_asd
):
    """Shared "Welch" (smoothing) process for the diagonal auto knots (used by every variant).
    """
    nk = model.n_knot_total
    asd_min, asd_max = asd_range
    s = 0.5 if log_asd else 1.0
    lb, ub, x0 = [], [], []
    cross_ref = None
    if welch_psd is not None:
        log_psd = _interp_log_psd(model._knot_freq, freq, welch_psd)
        detrend = 0.0
        if nulls == "trig":
            # subtract the sin² the Welch estimate already carries (env² in PSD)
            f_star0 = float(np.mean(f_star_range))
            env = np.abs(np.sin(np.pi * model._knot_freq / f_star0))
            detrend = 2.0 * np.log(np.maximum(env, 0.1))
        base = s * (log_psd - detrend)
        half = s * np.log(welch_factor)
        for c in range(3):
            lb.append(base[c] - half)
            ub.append(base[c] + half)
            x0.append(base[c])
        cross_ref = log_psd  # auto ≈ welch at anchor -> cross scale = sqrt(welch_i welch_j)
    else:
        lo, hi = (
            (np.log(asd_min), np.log(asd_max)) if log_asd
            else (2.0 * np.log(asd_min), 2.0 * np.log(asd_max))
        )
        for _ in range(3):
            lb.append(np.full(nk, lo))
            ub.append(np.full(nk, hi))
            x0.append(np.full(nk, 0.5 * (lo + hi)))
    names = [f"{ch}{ch}_{i}" for ch in CHANNELS for i in range(nk)]
    return lb, ub, x0, names, cross_ref


def _append_null_block(lb, ub, x0, names, nulls, null_priors, f_star_range):
    """Append the shared null-parameter block in place (trig ``f*`` or Lorentzians)."""
    if nulls == "trig":
        lb.append(np.array([f_star_range[0]]))
        ub.append(np.array([f_star_range[1]]))
        x0.append(np.array([float(np.mean(f_star_range))]))
        names += ["f_star"]
    else:
        nlb, nub, nx0, nnames = _null_blocks(null_priors)
        lb += nlb
        ub += nub
        x0 += nx0
        names += nnames


def build_bounds(
    model,
    asd_range,
    null_priors=None,
    f_star_range=None,
    welch_psd=None,
    freq=None,
    welch_factor=1000.0,
):
    """Box bounds, x0 and names for the direct unmodelled model.
    """
    nk = model.n_knot_total
    _, asd_max = asd_range
    cross_max = float(asd_max ** 2)
    nulls = getattr(model, "_nulls", "lorentzian")

    lb, ub, x0, names, cross_ref = _diagonal_blocks(
        model, asd_range, welch_psd, freq, welch_factor, nulls, f_star_range,
        log_asd=False,
    )

    if cross_ref is not None:
        cross_scale = {
            (i, j): welch_factor * np.exp(0.5 * (cross_ref[i] + cross_ref[j]))
            for (i, j) in CROSS
        }
    else:
        cross_scale = {(i, j): np.full(nk, cross_max) for (i, j) in CROSS}
    parts = ("re", "im") if getattr(model, "_fit_imag", True) else ("re",)
    for part in parts:
        for (i, j) in CROSS:
            lb.append(-cross_scale[(i, j)])
            ub.append(cross_scale[(i, j)])
            x0.append(np.zeros(nk))
            names += [f"{CHANNELS[i]}{CHANNELS[j]}_{part}_{k}" for k in range(nk)]

    _append_null_block(lb, ub, x0, names, nulls, null_priors, f_star_range)
    return (np.concatenate(lb), np.concatenate(ub)), np.concatenate(x0), names


def _null_blocks(null_priors):
    """Per-channel null prior blocks (one (f0, Q, amplitude) block per null)."""
    lb, ub, x0, names = [], [], [], []
    for ch in CHANNELS:
        for k, null in enumerate(null_priors):
            f0r, qr, ar = null["f0"], null["q"], null["amplitude"]
            lb.append(np.array([f0r[0], qr[0], ar[0]]))
            ub.append(np.array([f0r[1], qr[1], ar[1]]))
            x0.append(np.array([np.mean(f0r), np.mean(qr), np.mean(ar)]))
            names += [f"{ch}_null{k}_f0", f"{ch}_null{k}_Q", f"{ch}_null{k}_amp"]
    return lb, ub, x0, names


def build_bounds_cholesky(
    model,
    asd_range,
    null_priors=None,
    f_star_range=None,
    welch_psd=None,
    freq=None,
    welch_factor=1000.0,
    weight_bound=2.0,
):
    """Box bounds, x0 and names for the Cholesky model (``C = L L†``).
    """
    nk = model.n_knot_total
    nulls = getattr(model, "_nulls", "lorentzian")

    # diagonal log-ASD knots (Cholesky factor; C_ii = exp(2·diag)·notch) — same
    # Welch process as the other variants, with the log-ASD (½) scaling.
    lb, ub, x0, names, _ = _diagonal_blocks(
        model, asd_range, welch_psd, freq, welch_factor, nulls, f_star_range,
        log_asd=True,
    )

    # off-diagonal Cholesky weights (dimensionless), started at zero; imag is
    # dropped entirely when the model is not fitting imaginary parts.
    parts = ("re", "im") if getattr(model, "_fit_imag", True) else ("re",)
    for part in parts:
        for (i, j) in CHOL_OFF:
            lb.append(np.full(nk, -weight_bound))
            ub.append(np.full(nk, weight_bound))
            x0.append(np.zeros(nk))
            names += [f"L{i}{j}_{part}_{k}" for k in range(nk)]

    _append_null_block(lb, ub, x0, names, nulls, null_priors, f_star_range)
    return (np.concatenate(lb), np.concatenate(ub)), np.concatenate(x0), names
