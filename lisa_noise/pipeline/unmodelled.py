# Licensed under an apache style license -- see LICENSE.md
"""The unmodelled pipeline: splines with inverted Lorentzians at the TDI nulls."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from lisa_noise.config import load_config
from lisa_noise.io.read import _read_mapping
from lisa_noise.likelihood.likelihood import (
    log_likelihood_cross,
    log_likelihood_diagonal,
)
from lisa_noise.pipeline.pipeline import _PIPELINE_TYPES, Pipeline, SetupData
from lisa_noise.types import SegmentData
from lisa_noise.unmodelled.model import NoiseModel, median_psd, pairs
from lisa_noise.unmodelled.processing import load_segment_pycbc
from lisa_noise.unmodelled.utils import AET_from_XYZ

logger = logging.getLogger(__name__)

_SETTINGS = (
    "basis",
    "processing",
    "pycbc",
    "science_band",
    "n_knots",
    "n_ghost",
    "n_lorentz",
    "lorentzian",
)


class UnmodelledPipeline(Pipeline):
    """Fit one channel, one pair, or (``part=None``) the full 3x3 covariance."""

    def __init__(self, config: dict, segment_idx: int, part: str | None = None) -> None:
        config = _with_blocked_settings(config)
        super().__init__(config, segment_idx, part)
        parts = _parts(config["unmodelled"])
        if part not in parts:
            raise ValueError(f"Unknown channel or pair {part!r}. Available: {parts}")

    @classmethod
    def parts(cls, config: dict) -> list[str | None]:
        return _parts(_with_blocked_settings(config)["unmodelled"])

    def _load_data(self) -> SegmentData:
        """Load the segment; the columns of ``data_xyz`` are the channels of the basis."""
        cfg = self.config["unmodelled"]
        if cfg["processing"] == "pycbc":
            options = cfg["pycbc"]
            segment = load_segment_pycbc(
                self.config["general"]["input_file"],
                self.segment_idx,
                self._science_band(),
                highpass=(
                    options["highpass_before_taper"],
                    options["highpass_after_taper"],
                ),
                alpha=options["alpha"],
                taper_duration=options["taper_duration"],
                min_taper_duration=options["min_taper_duration"],
            )
        else:
            segment = super()._load_data()
        if cfg["basis"] == "AET":
            segment = replace(segment, data_xyz=AET_from_XYZ(segment.data_xyz))
        return segment

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        cfg = self.config["unmodelled"]
        settings = {key: cfg[key] for key in _SETTINGS}
        if xp is np:
            model = NoiseModel(settings)
        else:
            from lisa_noise.unmodelled.model_jax import JaxNoiseModel

            model = JaxNoiseModel(settings, segment.freq)
        names, bounds, start_bounds = model.build_priors(cfg["priors"], self.part)
        if self.part is None:
            model_callable = model.covariance
        elif len(self.part) == 1:
            model_callable = model.psd
        else:
            model_callable = model.coherency

        extras = {
            "settings": settings,
            "part": self.part,
            "n_samples": int(segment.n_samples),
            "delta_t": float(segment.delta_t),
        }
        if cfg["cross_from"]:
            extras["cross_from"] = cfg["cross_from"]
            extras["n_psd_draws"] = int(cfg["n_psd_draws"])

        return SetupData(
            model_name="unmodelled",
            science_band=self._science_band(),
            model_callable=model_callable,
            x0=0.5 * (start_bounds[0] + start_bounds[1]),
            bounds=bounds,
            param_names=names,
            geometry={
                "t0": float(segment.t0),
                "ltts": np.empty(0),
                "duration": float(segment.n_samples * segment.delta_t),
            },
            output_extras=extras,
            start_bounds=start_bounds,
        )

    def build_likelihood(
        self, segment: SegmentData, setup: SetupData, xp: Any
    ) -> Callable[[Any], Any]:
        if self.part is None:
            return super().build_likelihood(segment, setup, xp)

        cfg = self.config["unmodelled"]
        columns = [cfg["basis"].index(channel) for channel in self.part]
        data = segment.data_xyz[:, columns]
        common = (setup.model_callable, segment.n_samples, segment.delta_t)

        if len(self.part) == 1:

            def like_fn(parameters):
                return log_likelihood_diagonal(
                    parameters, segment.freq, data[:, 0], *common, xp=xp
                )

        else:
            psd_i, psd_j = (
                xp.asarray(
                    median_psd(
                        Path(cfg["cross_from"])
                        / f"segment_{self.segment_idx}_{channel}.h5",
                        np.asarray(segment.freq),
                        cfg["n_psd_draws"],
                    )
                )
                for channel in self.part
            )

            def like_fn(parameters):
                return log_likelihood_cross(
                    parameters, segment.freq, data, psd_i, psd_j, *common, xp=xp
                )

        if xp is not np:
            import jax

            like_fn = jax.jit(like_fn)
        return like_fn


def _parts(cfg: dict[str, Any]) -> list[str | None]:
    """The channels, the pairs, or ``[None]`` for the full covariance."""
    if cfg["blocked"]:
        return list(cfg["basis"])
    if cfg["cross_from"]:
        return pairs(cfg["basis"])
    return [None]


def _with_blocked_settings(config: dict) -> dict:
    """The config with the model settings of the blocked run in ``cross_from``, if set."""
    cfg = config["unmodelled"]
    if not cfg["cross_from"]:
        return config

    files = sorted(Path(cfg["cross_from"]).glob("segment_*_?.h5"))
    if not files:
        raise FileNotFoundError(
            f"No single-channel results (segment_*_A.h5, ...) in {cfg['cross_from']}. "
            "Run the pipeline with unmodelled.blocked: true first."
        )
    with h5py.File(files[0], "r") as f:
        settings = _read_mapping(f["extras/settings"])

    defaults = load_config()["unmodelled"]
    for key in _SETTINGS:
        if cfg[key] == settings[key]:
            continue
        if cfg[key] != defaults[key]:
            raise ValueError(
                f"config.unmodelled.{key} is {cfg[key]}, but the blocked run in "
                f"{cfg['cross_from']} used {settings[key]}. Remove it from the "
                "config: the cross terms use the settings of the blocked run."
            )
        logger.info("Using %s = %s of the blocked run.", key, settings[key])
    return {**config, "unmodelled": {**cfg, **settings}}


_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
