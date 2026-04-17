"""
Write LISA noise products to HDF5.

This module provides functions for computing and persisting TDI-2 covariance
matrices estimated from MCMC posterior samples:

- `compute_covariance_from_samples`: Rebuilds the noise model for one segment,
  evaluates it at the posterior-median parameters, and returns the covariance.
- `write_covariance`: Writes a covariance matrix (and its frequency grid) for
  one segment into an HDF5 file.
"""

import pathlib

import h5py
import numpy as np

from MojitoProcessor.io.read import load_processed

from lisa_noise.io.read import read_eryn_backend
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots


def compute_covariance_from_samples(
    backend_path,
    processed_path,
    segment_index,
    science_band=(1e-4, 1e-1),
    n_tail=None,
    burn=0,
):
    """Compute the posterior-median TDI-2 covariance matrix for one segment.

    Reconstructs the noise model from the processed data, draws posterior
    samples from the eryn backend, and evaluates the model at the
    parameter-wise median of those samples.

    Parameters
    ----------
    backend_path : str or pathlib.Path
        Path to the eryn HDF5 backend for this segment.
    processed_path : str or pathlib.Path
        Path to the processed segments HDF5 file produced by MojitoProcessor.
    segment_index : int
        Segment index (e.g. ``1`` maps to ``"segment1"``).
    science_band : tuple of float, optional
        ``(f_low, f_high)`` in Hz defining the science band.
        Default is ``(1e-4, 1e-1)``.
    n_tail : int or None, optional
        If an integer, use only the last ``n_tail`` steps of the cold chain
        (after burn-in) to compute the median.  If ``None`` (default), all
        post-burn-in steps are used.
    burn : int, optional
        Additional steps to discard from the start of the chain before
        selecting samples.  Default is 0.

    Returns
    -------
    freq_sci : ndarray, shape (Nf,)
        Science-band frequency grid in Hz.
    covariance : ndarray, shape (Nf, 3, 3), complex
        Posterior-median TDI-2 XYZ covariance matrix.
    """
    seg_name = f"segment{segment_index}"

    # ── Load processed data and build frequency grid ─────────────────────────
    segments, raw = load_processed(processed_path)
    noise_data = segments[seg_name]
    freq, _ = noise_data.fft()
    science_mask = (freq >= science_band[0]) & (freq <= science_band[1])
    freq_sci = freq[science_mask]

    # ── Reconstruct knot structure and noise model ───────────────────────────
    knots = build_knots(freq_sci)
    metadata = raw[seg_name]
    noise_model = TDI2NoiseModel(freq_sci, metadata, knots, t0=noise_data.t0)

    # ── Load posterior samples and compute median parameters ─────────────────
    chain, _ = read_eryn_backend(backend_path, burn=burn)

    samples = chain[-n_tail:] if n_tail is not None else chain
    flat_samples = samples.reshape(-1, chain.shape[-1])  # (n_samples, ndim)
    param_median = np.median(flat_samples, axis=0)

    # ── Evaluate covariance at posterior median ───────────────────────────────
    covariance = noise_model(freq_sci, param_median)  # (Nf, 3, 3) complex

    return freq_sci, covariance


def write_covariance(output_path, segment_name, freq, covariance, overwrite=False):
    """Write a covariance matrix for one segment to an HDF5 file.

    The file is opened in append mode, so multiple calls with different
    ``segment_name`` values accumulate segments in a single file.

    HDF5 layout::

        /<segment_name>/freq        float64  (Nf,)
        /<segment_name>/covariance  complex128  (Nf, 3, 3)

    Parameters
    ----------
    output_path : str or pathlib.Path
        Path to the output HDF5 file.  Created if it does not exist.
    segment_name : str
        Group name for this segment (e.g. ``"segment1"``).
    freq : ndarray, shape (Nf,)
        Frequency grid in Hz.
    covariance : ndarray, shape (Nf, 3, 3), complex
        TDI-2 XYZ covariance matrix.
    overwrite : bool, optional
        If ``True``, replace an existing ``segment_name`` group.
        If ``False`` (default), raise ``ValueError`` when the group exists.

    Raises
    ------
    ValueError
        If ``segment_name`` already exists in the file and ``overwrite=False``.
    """
    output_path = pathlib.Path(output_path)

    with h5py.File(output_path, "a") as f:
        if segment_name in f:
            if overwrite:
                del f[segment_name]
            else:
                raise ValueError(
                    f"'{segment_name}' already exists in '{output_path}'. "
                    "Pass overwrite=True to replace it."
                )
        grp = f.create_group(segment_name)
        grp.create_dataset("freq", data=np.asarray(freq, dtype=np.float64))
        grp.create_dataset(
            "covariance", data=np.asarray(covariance, dtype=np.complex128)
        )
