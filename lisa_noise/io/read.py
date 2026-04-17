"""
Read and process LISA TDI data from Mojito L1 HDF5 files.

This module provides two functions for ingesting raw LISA data products:

- `read_mojito_data`: Loads TDI observables, light travel times, spacecraft
  orbits, and noise estimates from a Mojito pipeline output file.
- `process_mojito_data`: Applies a configurable processing pipeline to the
  loaded data, including downsampling, bandpass filtering, edge trimming,
  temporal segmentation, and windowing.
"""

from eryn.backends import HDFBackend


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
