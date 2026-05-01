#!/usr/bin/env python
"""
verify_segment.py — sanity-check MLE inference output for one segment.

Reconstructs the TDI-2 noise covariance from the stored MLE parameters and
compares it against:
  1. The L1 noise estimates stored in raw_data (from MojitoProcessor)
  2. The data periodogram computed from the processed FFT

Usage
-----
    python verify_segment.py \
        --result  /data/altair/lisa/mojito_data/results_from_pipeline/segment_0.h5 \
        --data    /path/to/processed_segments.h5 \
        [--output  plot.png]          # omit to show interactively
"""

import argparse

import h5py
import numpy as np
import matplotlib.pyplot as plt

from MojitoProcessor.io.read import load_processed
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import psds_from_cfg

# XYZ → AET rotation matrix
_U_AET = np.array(
    [
        [-1 / np.sqrt(2), 0, 1 / np.sqrt(2)],
        [1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)],
        [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
    ]
)


# ── HDF5 helpers ──────────────────────────────────────────────────────────────


def _load_inference_result(path):
    """Read MLE params and knot geometry from a write_inference_result HDF5.

    Returns
    -------
    segment_idx : int
    science_band : (f_min, f_max)
    tma_freq, tma_ghost_mask : all TMA knot frequencies and ghost mask
    oms_freq, oms_ghost_mask : all OMS knot frequencies and ghost mask
    mle_tma, mle_oms : free-knot MLE log10 values
    """
    with h5py.File(path, "r") as f:
        segment_idx = int(f["metadata"].attrs["segment_idx"])
        science_band = tuple(float(v) for v in f["metadata/science_band"][:])

        tma_freq = f["metadata/knots/tma_freq"][:]
        tma_ghost_mask = f["metadata/knots/tma_ghost_mask"][:].astype(bool)
        oms_freq = f["metadata/knots/oms_freq"][:]
        oms_ghost_mask = f["metadata/knots/oms_ghost_mask"][:].astype(bool)

        mle_grp = f["inference/MLE"]
        tma_keys = sorted(
            [k for k in mle_grp.attrs if k.startswith("tma_")],
            key=lambda k: int(k.split("_")[1]),
        )
        oms_keys = sorted(
            [k for k in mle_grp.attrs if k.startswith("oms_")],
            key=lambda k: int(k.split("_")[1]),
        )
        mle_tma = np.array([float(mle_grp.attrs[k]) for k in tma_keys])
        mle_oms = np.array([float(mle_grp.attrs[k]) for k in oms_keys])

    return (
        segment_idx,
        science_band,
        tma_freq,
        tma_ghost_mask,
        oms_freq,
        oms_ghost_mask,
        mle_tma,
        mle_oms,
    )


def _reconstruct_knots(
    tma_freq, tma_ghost_mask, mle_tma, oms_freq, oms_ghost_mask, mle_oms
):
    """Rebuild the full knots dict needed by TDI2NoiseModel.

    Ghost knot log10 values are re-derived from the parametric instrument model —
    the same fixed values used at setup time.
    """
    tma_log10 = np.empty(len(tma_freq))
    tma_log10[~tma_ghost_mask] = mle_tma
    if tma_ghost_mask.any():
        S_ghost, _ = psds_from_cfg(tma_freq[tma_ghost_mask])
        tma_log10[tma_ghost_mask] = np.log10(S_ghost)

    oms_log10 = np.empty(len(oms_freq))
    oms_log10[~oms_ghost_mask] = mle_oms
    if oms_ghost_mask.any():
        _, S_ghost = psds_from_cfg(oms_freq[oms_ghost_mask])
        oms_log10[oms_ghost_mask] = np.log10(S_ghost)

    return {
        "tma": {
            "freq": tma_freq,
            "log10_value": tma_log10,
            "ghost_mask": tma_ghost_mask,
        },
        "oms": {
            "freq": oms_freq,
            "log10_value": oms_log10,
            "ghost_mask": oms_ghost_mask,
        },
    }


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Verify MLE noise inference for one segment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--result",
        required=True,
        metavar="SEG.h5",
        help="Inference result HDF5 (from write_inference_result).",
    )
    parser.add_argument(
        "--data",
        required=True,
        metavar="PROCESSED.h5",
        help="Processed segment data HDF5 (MojitoProcessor output).",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PLOT.png",
        help="Save figure to path (omit for interactive display).",
    )
    args = parser.parse_args()

    # -- Load MLE result -------------------------------------------------------
    (
        seg_idx,
        science_band,
        tma_freq,
        tma_ghost_mask,
        oms_freq,
        oms_ghost_mask,
        mle_tma,
        mle_oms,
    ) = _load_inference_result(args.result)

    print(f"Segment:      {seg_idx}")
    print(f"Science band: {science_band[0]:.2e} – {science_band[1]:.2e} Hz")
    print(f"Free params:  {len(mle_tma)} TMA + {len(mle_oms)} OMS")

    # -- Load processed segment data -------------------------------------------
    processed_data_segments, raw_data = load_processed(args.data, segment_ids=[seg_idx])
    segment_key = f"segment{seg_idx}"

    noise_data = processed_data_segments[segment_key]
    segment_ltts = raw_data[
        f"{segment_key}_ltts"
    ]  # LTT metadata dict for TDI2NoiseModel

    freq, fft_dict = noise_data.fft()
    N = noise_data.N
    dt = noise_data.dt
    t0 = noise_data.t0

    f_min, f_max = science_band
    sci_mask = (freq >= f_min) & (freq <= f_max)
    freq_sci = np.asarray(freq[sci_mask])
    data_arr = np.column_stack(
        [fft_dict["X"][sci_mask], fft_dict["Y"][sci_mask], fft_dict["Z"][sci_mask]]
    )  # (Nf, 3) complex
    print(f"Science-band bins: {len(freq_sci)}")

    # -- L1 noise estimates from raw_data (shape: 731 days × 1000 bins × 3 × 3) -
    # Use day 0. Frequency axis runs from 1e-5 to 1 Hz (log-spaced, 1000 bins).
    # Divide by laser_frequency to convert to fractional-frequency units, then
    # interpolate onto freq_sci so all three lines share the same grid.
    ne = raw_data["noise_estimates"]
    laser_freq = float(raw_data["metadata"]["laser_frequency"])
    l1_freq_full = np.logspace(-5, 0, ne["xyz"].shape[1])

    def _interp_l1(covariance_day):
        """Interpolate one day's (1000, 3, 3) L1 covariance onto freq_sci."""
        out = np.empty((len(freq_sci), 3, 3))
        for i in range(3):
            for j in range(3):
                out[:, i, j] = np.interp(
                    freq_sci,
                    l1_freq_full,
                    covariance_day[:, i, j] / laser_freq**2,
                )
        return out

    # Map segment → day index: segment N starts at N × segment_duration days.
    segment_duration_days = N * dt / 86400.0
    day_idx = int(round(seg_idx * segment_duration_days))
    day_idx = min(day_idx, ne["xyz"].shape[0] - 1)  # safety clip

    l1_xyz = _interp_l1(ne["xyz"][day_idx])  # (Nf, 3, 3) on freq_sci
    l1_aet = _interp_l1(ne["aet"][day_idx])  # (Nf, 3, 3) on freq_sci
    print(
        f"L1 noise estimate: day {day_idx} (segment {seg_idx}, "
        f"{segment_duration_days:.1f}-day segments), {len(freq_sci)} bins"
    )
    # -- Reconstruct TDI2NoiseModel and evaluate at MLE ------------------------
    knots = _reconstruct_knots(
        tma_freq, tma_ghost_mask, mle_tma, oms_freq, oms_ghost_mask, mle_oms
    )
    model = TDI2NoiseModel(freq_sci, segment_ltts, knots, t0=t0)
    params = np.concatenate([mle_tma, mle_oms])

    C_mle = np.asarray(model(freq_sci, params))  # (Nf, 3, 3) complex XYZ
    C_aet = _U_AET @ C_mle @ _U_AET.T  # (Nf, 3, 3) complex AET

    # -- Periodogram -----------------------------------------------------------
    psd_fac = 2.0 * dt / N
    pgram = np.abs(data_arr) ** 2 * psd_fac  # (Nf, 3)  X, Y, Z

    Xf, Yf, Zf = data_arr[:, 0], data_arr[:, 1], data_arr[:, 2]
    pgram_A = np.abs((Zf - Xf) / np.sqrt(2)) ** 2 * psd_fac
    pgram_E = np.abs((Xf - 2 * Yf + Zf) / np.sqrt(6)) ** 2 * psd_fac
    pgram_T = np.abs((Xf + Yf + Zf) / np.sqrt(3)) ** 2 * psd_fac

    # -- Figure ----------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    fig.suptitle(
        f"Segment {seg_idx} — MLE covariance vs L1 estimate & periodogram", fontsize=13
    )

    rows = [
        (
            "X",
            pgram[:, 0],
            np.real(C_mle[:, 0, 0]),
            "A",
            pgram_A,
            np.real(C_aet[:, 0, 0]),
        ),
        (
            "Y",
            pgram[:, 1],
            np.real(C_mle[:, 1, 1]),
            "E",
            pgram_E,
            np.real(C_aet[:, 1, 1]),
        ),
        (
            "Z",
            pgram[:, 2],
            np.real(C_mle[:, 2, 2]),
            "T",
            pgram_T,
            np.real(C_aet[:, 2, 2]),
        ),
    ]

    for row_idx, (xyz_ch, psd_xyz, mle_xyz, aet_ch, psd_aet, mle_aet) in enumerate(
        rows
    ):
        for col_idx, (ch, psd_data, mle_psd, l1_diag) in enumerate(
            [
                (xyz_ch, psd_xyz, mle_xyz, l1_xyz[:, row_idx, row_idx]),
                (aet_ch, psd_aet, mle_aet, l1_aet[:, row_idx, row_idx]),
            ]
        ):
            ax = axes[row_idx, col_idx]
            ax.loglog(
                freq_sci, psd_data, color="0.72", lw=0.5, alpha=0.8, label="Periodogram"
            )
            ax.loglog(freq_sci, mle_psd, color="C0", lw=1.8, label="MLE model")
            ax.loglog(
                freq_sci,
                l1_diag,
                color="red",
                lw=1.4,
                ls="--",
                label="L1 noise estimate",
            )
            ax.set_ylabel(f"TDI-{ch} PSD [Hz$^{{-1}}$]")
            ax.set_xlim(science_band)
            ax.grid(True, which="both", alpha=0.3)

    axes[0, 0].set_title("XYZ channels")
    axes[0, 1].set_title("AET channels")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("Frequency [Hz]")
    axes[-1, 1].set_xlabel("Frequency [Hz]")

    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved → {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
