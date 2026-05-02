import logging
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from mojito.download import download_brick, download_file
from mojito.writer import combine_bricks

from MojitoProcessor.process.sigprocess import process_pipeline
from MojitoProcessor.io.read import (
    load_file,
    load_processed,
    report_info_from_loaded_file,
)
from MojitoProcessor.io.write import write

# Show pipeline progress at INFO level
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s | %(message)s",
)

DOWNLOAD_FILE = False
# mojito_data_file = "/data/altair/lisa/mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
mojito_data_file = "/data/altair/lisa/mojito_data/combined_data/FULL_DATA_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
Path(mojito_data_file).parent.mkdir(parents=True, exist_ok=True)
if DOWNLOAD_FILE:
    combined_path = download_brick("combined")
    brick_paths = [combined_path]
    combine_bricks(brick_paths, output_path=mojito_data_file)

# ── How many days to load (lazy slicing — only reads what is needed) ───────────
print("Now loading in the data")
load_days = None  # set to None to load the full dataset
data = load_file(mojito_data_file, load_days=load_days)

n_samples = len(data["tdis"]["X"])
duration = n_samples * data["dt"]
print(f"Loaded: {n_samples:,} samples @ {data['fs']} Hz ({duration / 86400:.2f} days)")
print(f"TDI channels: {list(data['tdis'].keys())}")

# ── Pipeline parameters ───────────────────────────────────────────────────────

# Downsampling parameters
downsample_kwargs = {
    "target_fs": 4.0,  # Hz — target sampling rate (None = no downsampling).
    "kaiser_window": 31.0,  # Kaiser window beta parameter (higher = more aggressive anti-aliasing)
}

print(downsample_kwargs["target_fs"])

# Filter parameters
filter_kwargs = {
    "highpass_cutoff": 5e-6,  # Hz — high-pass cutoff (always applied)
    # "lowpass_cutoff": 0.8
    # * downsample_kwargs[
    #     "target_fs"
    # ],  # Hz — low-pass cutoff (set None for high-pass only)
    "order": 2,  # Butterworth filter order
}

# Trim parameters
trim_kwargs = {
    "fraction": 0.02,  # Fraction of post-downsample duration trimmed from each end.
    # Total amount of data remaining is (1 - fraction) * N, for N
    # the number of samples after downsampling.
}

# Segmentation parameters
truncate_kwargs = {
    "days": 7.0,  # Segment length in days (splits dataset into 7-day chunks)
}

# Window parameters
window_kwargs = {
    "window": "tukey",  # Window type: 'tukey', 'hann', 'hamming', 'blackman', `planck`, or None for no windowing
    "alpha": 0.025,  # Taper fraction for Tukey window
}
# ─────────────────────────────────────────────────────────────────────────────
print("Now processing segments")
processed_segments = process_pipeline(
    data,
    downsample_kwargs=downsample_kwargs,
    filter_kwargs=filter_kwargs,
    trim_kwargs=trim_kwargs,
    truncate_kwargs=truncate_kwargs,
    window_kwargs=window_kwargs,
)

output_path = Path("/data/altair/lisa/mojito_data/processed_segments/processed_full_data_segments_full.h5")
output_path.parent.mkdir(parents=True, exist_ok=True)

print("Now writing to disk")
write(
    output_path=output_path,
    segments=processed_segments,
    raw_data=data,
    filter_kwargs=filter_kwargs,
    downsample_kwargs=downsample_kwargs,
    trim_kwargs=trim_kwargs,
    truncate_kwargs=truncate_kwargs,
    window_kwargs=window_kwargs,
)

print(f"Wrote segments 0, 2, 3 to: {output_path}")