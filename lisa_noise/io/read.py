"""
Read LISA noise products from HDF5.

- `read_eryn_backend`: Load posterior samples from an eryn HDF5 backend.
- `build_covariance_from_knots`: Reconstruct the TDI-2 covariance matrix from
  a compact knot file written by :func:`~lisa_noise.io.write.write_knots`.
"""

import pathlib

import h5py
import numpy as np
from eryn.backends import HDFBackend

from lisa_noise.modelled.compute_covariance import TDI2NoiseModel


def read_eryn_backend(path, burn=0):
    """Read posterior samples from an eryn HDF5 backend.

    Extracts the cold chain (temperature index 0) and its log-likelihood,
    squeezing out the ``nleaves_max`` dimension (always 1 for fixed-dimension
    sampling).

    Parameters
    ----------
    path : str or pathlib.Path
        Path to an eryn HDF5 backend file.
    burn : int, optional
        Number of steps to discard from the start of the stored chain as
        additional burn-in.  Default is 0 (no extra burn-in).

    Returns
    -------
    chain : ndarray, shape (nsteps, nwalkers, ndim)
        Cold-chain posterior samples.
    log_like : ndarray, shape (nsteps, nwalkers)
        Log-likelihood values for the cold chain.
    """
    reader = HDFBackend(path, read_only=True)

    # eryn shape: (nsteps, ntemps, nwalkers, nleaves_max, ndim)
    chain = reader.get_chain()["model_0"][burn:]
    # eryn shape: (nsteps, ntemps, nwalkers)
    log_like = reader.get_log_like()[burn:]

    # Select cold chain (temp 0) and squeeze nleaves_max dimension
    chain = chain[:, 0, :, 0, :]  # (nsteps, nwalkers, ndim)
    log_like = log_like[:, 0, :]  # (nsteps, nwalkers)

    return chain, log_like


def build_covariance_from_knots(path, freq, t0):
    """Reconstruct the TDI-2 covariance matrix from a compact knot file.

    Selects the segment whose stored ``t0`` is closest to the requested ``t0``,
    then evaluates the TDI-2 XYZ covariance at the posterior-median knot values
    and the pre-evaluated LTT geometry for that segment.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to an HDF5 knot file written by
        :func:`~lisa_noise.io.write.write_knots`.
    freq : ndarray, shape (Nf,)
        Frequency grid in Hz at which to evaluate the covariance.
    t0 : float
        Requested TCB epoch in seconds.  The segment with the nearest stored
        ``t0`` is used.

    Returns
    -------
    covariance : ndarray, shape (Nf, 3, 3), complex
        TDI-2 XYZ covariance matrix evaluated at the posterior-median knots.
    """
    path = pathlib.Path(path)

    with h5py.File(path, "r") as f:
        seg_names = list(f.keys())

        # ── Find the segment with the nearest stored t0 ──────────────────────
        stored_t0s = np.array([f[seg].attrs["t0"] for seg in seg_names])
        nearest = seg_names[int(np.argmin(np.abs(stored_t0s - t0)))]
        grp = f[nearest]

        # ── Load knot arrays ─────────────────────────────────────────────────
        tma_knot_freqs = grp["TMA_knots"][:]
        tma_log_vals = grp["TMA_log_knot_vals"][:]
        tma_ghost_mask = grp["TMA_ghost_mask"][:].astype(bool)

        oms_knot_freqs = grp["OMS_knots"][:]
        oms_log_vals = grp["OMS_log_knot_vals"][:]
        oms_ghost_mask = grp["OMS_ghost_mask"][:].astype(bool)

        ltts = grp["ltts"][:]  # (6,) pre-evaluated at t0_stored
        t0_stored = float(grp.attrs["t0"])

    # ── Reconstruct knots dict ───────────────────────────────────────────────
    knots = {
        "tma": {
            "freq": tma_knot_freqs,
            "log10_value": tma_log_vals,
            "ghost_mask": tma_ghost_mask,
        },
        "oms": {
            "freq": oms_knot_freqs,
            "log10_value": oms_log_vals,
            "ghost_mask": oms_ghost_mask,
        },
    }

    # ── Wrap stored LTT scalars into a minimal metadata dict ─────────────────
    # _interpolate_ltts uses scipy interp1d which requires >= 2 points.
    # Duplicating the stored value at two bracketing times gives a constant
    # interpolant that returns the exact stored scalar at t0_stored.
    ltt_keys = ["12", "23", "31", "13", "32", "21"]
    metadata = {
        "ltt_times": np.array([t0_stored - 1.0, t0_stored + 1.0]),
        "ltts": {k: np.array([v, v]) for k, v in zip(ltt_keys, ltts)},
    }

    # ── Build model and evaluate ─────────────────────────────────────────────
    noise_model = TDI2NoiseModel(freq, metadata, knots, t0=t0_stored)

    params = np.concatenate(
        [
            tma_log_vals[~tma_ghost_mask],
            oms_log_vals[~oms_ghost_mask],
        ]
    )

    return noise_model(freq, params)  # (Nf, 3, 3) complex
