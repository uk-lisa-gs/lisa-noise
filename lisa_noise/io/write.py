"""
Write LISA noise products to HDF5.

This module provides functions for computing and persisting the compact
knot-based noise model representation estimated from MCMC posterior samples:

- `compute_knots_from_samples`: Rebuilds the noise model for one segment,
  computes the posterior-median knot values, and returns a dict ready to write.
- `write_knots`: Writes the knot representation for one segment into an HDF5
  file, including pre-evaluated LTT scalars and segment metadata.
- 'write_mle': Writes the MLE values for the knots for one segment including
  useful metadata.

The output is compact (well under 1 KB per segment) and self-contained.
Downstream users can reconstruct the full TDI-2 covariance matrix using
`lisa_noise.io.read.build_covariance_from_knots`.
"""

from __future__ import annotations

import pathlib

import h5py
import numpy as np

from MojitoProcessor.io.read import load_processed

from lisa_noise.io.read import read_eryn_backend
from lisa_noise.modelled.compute_covariance import _interpolate_ltts
from lisa_noise.modelled.knots import build_knots


def compute_knots_from_samples(
    backend_path,
    processed_path,
    segment_index,
    science_band=(1e-4, 1e-1),
    n_tail=None,
    burn=0,
):
    """Compute the posterior-median knot representation for one segment.

    Reconstructs the noise model from the processed data, draws posterior
    samples from the eryn backend, and computes the parameter-wise median.
    The result is a compact dict suitable for passing to :func:`write_knots`.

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
        to compute the median.  If ``None`` (default), all post-burn-in steps
        are used.
    burn : int, optional
        Additional steps to discard from the start of the chain.  Default 0.

    Returns
    -------
    knot_data : dict
        Keys:

        - ``"TMA_knots"`` — all TMA knot frequencies (free + ghost), shape (N_tma,)
        - ``"TMA_log_knot_vals"`` — log10 values: posterior median at free knots,
          seed value at ghost knots, shape (N_tma,)
        - ``"TMA_ghost_mask"`` — bool array, True where knot is a ghost, shape (N_tma,)
        - ``"OMS_knots"``, ``"OMS_log_knot_vals"``, ``"OMS_ghost_mask"`` — same for OMS
        - ``"ltts"`` — LTT scalars pre-evaluated at ``t0``, shape (6,), link order
          [12, 23, 31, 13, 32, 21]
        - ``"t0"`` — TCB epoch (s) at which LTTs were evaluated
        - ``"t_start"`` — segment start time (s)
        - ``"t_end"`` — segment end time (s)
    """
    seg_name = f"segment{segment_index}"

    # ── Load processed data ──────────────────────────────────────────────────
    segments, raw = load_processed(processed_path)
    noise_data = segments[seg_name]

    if noise_data.t0 is None:
        raise ValueError(f"Segment '{seg_name}' has no t0 — cannot evaluate LTTs.")
    t0 = float(noise_data.t0)
    t_start = t0
    t_end = t0 + noise_data.N * noise_data.dt

    freq, _ = noise_data.fft()
    science_mask = (freq >= science_band[0]) & (freq <= science_band[1])
    freq_sci = freq[science_mask]

    # ── Build knot structure ─────────────────────────────────────────────────
    knots = build_knots(freq_sci)
    tma, oms = knots["tma"], knots["oms"]
    n_tma = int(np.sum(~tma["ghost_mask"]))

    # ── Load posterior samples and compute median ────────────────────────────
    chain, _ = read_eryn_backend(backend_path, burn=burn)
    samples = chain[-n_tail:] if n_tail is not None else chain
    flat_samples = samples.reshape(-1, chain.shape[-1])
    param_median = np.median(flat_samples, axis=0)

    # ── Reconstruct full log10 arrays (free=median, ghost=seed) ─────────────
    tma_log_vals = tma["log10_value"].copy()
    tma_log_vals[~tma["ghost_mask"]] = param_median[:n_tma]

    oms_log_vals = oms["log10_value"].copy()
    oms_log_vals[~oms["ghost_mask"]] = param_median[n_tma:]

    # ── Pre-evaluate LTTs at t0 ──────────────────────────────────────────────
    ltts = _interpolate_ltts(raw[seg_name], t0).squeeze()  # (6,)

    return {
        "TMA_knots": tma["freq"],
        "TMA_log_knot_vals": tma_log_vals,
        "TMA_ghost_mask": tma["ghost_mask"],
        "OMS_knots": oms["freq"],
        "OMS_log_knot_vals": oms_log_vals,
        "OMS_ghost_mask": oms["ghost_mask"],
        "ltts": ltts,
        "t0": t0,
        "t_start": t_start,
        "t_end": t_end,
    }


def write_knots(output_path, segment_name, knot_data, overwrite=False):
    """Write the knot representation for one segment to an HDF5 file.

    The file is opened in append mode so multiple segments can be written
    one at a time to the same output file.

    HDF5 layout::

        /<segment_name>/TMA_knots          float64  (N_tma,)
        /<segment_name>/TMA_log_knot_vals  float64  (N_tma,)
        /<segment_name>/TMA_ghost_mask     bool     (N_tma,)
        /<segment_name>/OMS_knots          float64  (N_oms,)
        /<segment_name>/OMS_log_knot_vals  float64  (N_oms,)
        /<segment_name>/OMS_ghost_mask     bool     (N_oms,)
        /<segment_name>/ltts               float64  (6,)

        Group attributes: t0, t_start, t_end  (scalar floats)

    Parameters
    ----------
    output_path : str or pathlib.Path
        Path to the output HDF5 file.  Created if it does not exist.
    segment_name : str
        Group name for this segment (e.g. ``"segment1"``).
    knot_data : dict
        Output of :func:`compute_knots_from_samples`.
    overwrite : bool, optional
        If ``True``, replace an existing group.  Default ``False``.

    Raises
    ------
    ValueError
        If ``segment_name`` already exists in the file and ``overwrite=False``.
    """
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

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

        # Arrays
        grp.create_dataset(
            "TMA_knots", data=np.asarray(knot_data["TMA_knots"], dtype=np.float64)
        )
        grp.create_dataset(
            "TMA_log_knot_vals",
            data=np.asarray(knot_data["TMA_log_knot_vals"], dtype=np.float64),
        )
        grp.create_dataset(
            "TMA_ghost_mask", data=np.asarray(knot_data["TMA_ghost_mask"], dtype=bool)
        )
        grp.create_dataset(
            "OMS_knots", data=np.asarray(knot_data["OMS_knots"], dtype=np.float64)
        )
        grp.create_dataset(
            "OMS_log_knot_vals",
            data=np.asarray(knot_data["OMS_log_knot_vals"], dtype=np.float64),
        )
        grp.create_dataset(
            "OMS_ghost_mask", data=np.asarray(knot_data["OMS_ghost_mask"], dtype=bool)
        )
        grp.create_dataset("ltts", data=np.asarray(knot_data["ltts"], dtype=np.float64))

        # Scalar metadata as group attributes
        grp.attrs["t0"] = float(knot_data["t0"])
        grp.attrs["t_start"] = float(knot_data["t_start"])
        grp.attrs["t_end"] = float(knot_data["t_end"])
Write LISA noise estimation results to HDF5 files.



def write_mle(
    filepath: str,
    x_mle: np.ndarray,
    knots: dict,
    *,
    converged: bool = True,
    n_iter: int = 0,
    segment: str = "segment0",
    science_band: tuple = (1e-4, 1e-1),
) -> None:
    """Write MLE results to an HDF5 file. WILL REFACTOR INTO PIPELINE LATER

    Parameters
    ----------
    filepath : str
        Path to the output HDF5 file (will be overwritten if it exists).
    x_mle : (ndim,) ndarray
        MLE parameter vector — log₁₀ PSD values at free knots, TMA then OMS.
    knots : dict
        Output of ``build_knots``, used to extract knot frequencies.
    converged : bool, optional
        Whether the optimiser converged according to scipy.
    n_iter : int, optional
        Number of optimiser iterations.
    segment : str, optional
        Label for the data segment processed, e.g. ``"segment0"``.
    science_band : (float, float), optional
        ``(f_low, f_high)`` science-band limits in Hz.
    """
    tma, oms = knots["tma"], knots["oms"]
    tma_freqs = tma["freq"][~tma["ghost_mask"]]
    oms_freqs = oms["freq"][~oms["ghost_mask"]]
    n_free_tma = len(tma_freqs)
    n_free_oms = len(oms_freqs)

    with h5py.File(filepath, "w") as f:
        # ── MLE results ──────────────────────────────────────────────────────
        mle = f.create_group("mle")
        mle.create_dataset("params", data=x_mle)
        mle.create_dataset("tma_knot_freqs", data=tma_freqs)
        mle.create_dataset("oms_knot_freqs", data=oms_freqs)
        mle.attrs["n_free_tma"] = n_free_tma
        mle.attrs["n_free_oms"] = n_free_oms

        # ── Run metadata ─────────────────────────────────────────────────────
        meta = f.create_group("metadata")
        meta.attrs["segment"] = segment
        meta.attrs["n_dim"] = n_free_tma + n_free_oms
        meta.attrs["converged"] = bool(converged)
        meta.attrs["n_iter"] = int(n_iter)
        meta.attrs["science_band_low_hz"] = float(science_band[0])
        meta.attrs["science_band_high_hz"] = float(science_band[1])
