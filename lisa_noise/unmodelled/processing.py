# Licensed under an apache style license -- see LICENSE.md
"""Alternative conditioning of the TDI time series, based on pycbc."""

import warnings

import h5py
import numpy as np
from scipy.signal import detrend
from scipy.signal.windows import tukey

from lisa_noise.types import SegmentData


def tukey_alpha(
    n, delta_t, alpha=None, taper_duration=None, min_taper_duration=None
):
    """Return the Tukey shape parameter to use

    Exactly one way of choosing the taper is used:

    * ``taper_duration`` given -> alpha is set so that each end is tapered
      over ``taper_duration`` seconds (``alpha`` must then be None).
    * otherwise ``alpha`` is used (default 0.05). If ``min_taper_duration``
      is given and the taper from ``alpha`` is shorter than that, alpha is
      raised so each end is tapered over ``min_taper_duration`` seconds.

    Parameters
    ----------
    n: int
        number of samples
    delta_t: float
        sample interval in seconds
    alpha: float, optional
        fraction of the series inside the taper (both ends together)
    taper_duration: float, optional
        seconds tapered at EACH end
    min_taper_duration: float, optional
        lower limit, in seconds at each end, on the taper set by ``alpha``
    """
    duration = n * delta_t
    if taper_duration is not None:
        if alpha is not None:
            raise ValueError("give either alpha or taper_duration, not both")
        alpha = 2 * taper_duration / duration
    else:
        alpha = 0.05 if alpha is None else alpha
        if min_taper_duration is not None:
            min_alpha = 2 * min_taper_duration / duration
            if alpha < min_alpha:
                warnings.warn(
                    f"alpha={alpha:g} tapers only {alpha * duration / 2 / 3600:.1f} h "
                    f"per side; raising it to {min_alpha:g} "
                    f"({min_taper_duration / 3600:.1f} h per side)"
                )
                alpha = min_alpha
    if not 0 <= alpha <= 1:
        raise ValueError(
            f"alpha={alpha:g} is outside [0, 1]: the series "
            f"({duration / 86400:.2f} d) is too short for this taper"
        )
    return alpha


def condition(
    data,
    delta_t,
    highpass=(8e-5, 5e-5),
    alpha=None,
    taper_duration=None,
    min_taper_duration=None,
):
    """Detrend, high-pass, taper and high-pass a time series

    Parameters
    ----------
    data: np.ndarray
        time series to condition
    delta_t: float
        sample interval in seconds
    highpass: tuple, optional
        pass-band edges in Hz of the high-pass filters applied before and
        after the taper (pycbc/LAL keep ~95% of the amplitude there)
    alpha: float, optional
        Tukey shape parameter; default 0.05 if ``taper_duration`` is not set
    taper_duration: float, optional
        seconds tapered at each end; overrides the fractional taper
    min_taper_duration: float, optional
        seconds per end below which a fractional (``alpha``) taper is
        lengthened; ~1.5-2 days suits the default high-pass frequencies
    """
    try:
        from pycbc.filter import highpass as pycbc_highpass
        from pycbc.types import TimeSeries
    except ImportError as exc:
        raise ImportError(
            "The pycbc processing requires pycbc: pip install 'lisa-noise[extras]'"
        ) from exc

    data = np.asarray(data, dtype=np.float64)  # float32 would use LAL's REAL4 filter
    if not np.all(np.isfinite(data)):
        raise ValueError("NaN/inf in data: split at gaps before conditioning")

    alpha = tukey_alpha(
        len(data),
        delta_t,
        alpha=alpha,
        taper_duration=taper_duration,
        min_taper_duration=min_taper_duration,
    )

    before, after = highpass
    series = TimeSeries(detrend(data, type="linear"), delta_t=delta_t)
    filtered = pycbc_highpass(series, before).numpy()
    tapered = tukey(len(filtered), alpha=alpha) * filtered
    return pycbc_highpass(TimeSeries(tapered, delta_t=delta_t), after).numpy()


def load_segment_pycbc(data_file, segment_idx, science_band, **kwargs):
    """Load a segment and condition it with pycbc

    Drop-in alternative to :func:`lisa_noise.io.read.load_segment`, starting
    from the same ``/processed/segment*`` time series.

    Parameters
    ----------
    data_file: str
        path to the processed HDF5 file
    segment_idx: int
        index of the segment to load
    science_band: tuple
        (f_min, f_max) in Hz used to crop the Fourier transform
    kwargs: dict, optional
        all kwargs passed to :func:`condition`
    """
    name = f"segment{int(segment_idx)}"
    with h5py.File(data_file, "r") as f:
        if name not in f["processed"]:
            raise KeyError(
                f"Segment {name!r} not found in processed data. "
                f"Available: {list(f['processed'])}"
            )
        group = f["processed"][name]
        time = group["t"][:]
        xyz = [group[channel][:] for channel in "XYZ"]

    delta_t = float(time[1] - time[0])
    xyz = [condition(channel, delta_t, **kwargs) for channel in xyz]

    f_min, f_max = float(science_band[0]), float(science_band[1])
    freq = np.fft.rfftfreq(len(time), d=delta_t)
    mask = (freq >= f_min) & (freq <= f_max)
    return SegmentData(
        segment_idx=int(segment_idx),
        input_file=str(data_file),
        freq=freq[mask],
        data_xyz=np.column_stack([np.fft.rfft(channel)[mask] for channel in xyz]),
        n_samples=len(time),
        delta_t=delta_t,
        t0=float(time[0]),
        ltts=None,
        science_band=(f_min, f_max),
    )
