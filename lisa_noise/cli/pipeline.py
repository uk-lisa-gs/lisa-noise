# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from lisa_noise.config import load_config
from lisa_noise.inference import Inference, InferenceMetadata
from lisa_noise.io.read import load_segment
from lisa_noise.io.write import write_inference_result
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.logging import get_logger
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel, _interpolate_ltts
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds

_logger = get_logger("pipeline")

_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


class Pipeline:
    """Base for single-segment noise pipelines."""

    def __init__(self, config: dict) -> None:
        self.config = config

    @classmethod
    def from_config(cls, config_path: str, segment_idx: int) -> Pipeline:
        """Load config once and return the correct pipeline subclass."""
        # Read user config first to determine model type, then re-merge so that
        # modelled_default.yaml provides base values the user config can override.
        user_cfg = load_config(config_path)
        model_type = str(user_cfg["general"]["model"])
        default_path = (
            Path(__file__).parent.parent / model_type / f"{model_type}_default.yaml"
        )
        config = (
            load_config(default_path, config_path)
            if default_path.exists()
            else user_cfg
        )
        config["segment_idx"] = segment_idx
        if model_type not in _PIPELINE_TYPES:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_PIPELINE_TYPES)}"
            )
        return _PIPELINE_TYPES[model_type](config)

    def _load_data(self) -> None:
        """Load and process the Mojito data file."""
        science_band_cfg = self.config[self.config["general"]["model"]]["science_band"]
        science_band = (science_band_cfg["f_min"], science_band_cfg["f_max"])
        (
            self._freq_sci,
            self._data_arr,
            self._N,
            self._delta_t,
            self._t0,
            self._raw_data,
            self._ltts,
        ) = load_segment(
            self.config["general"]["input_file"],
            self.config["segment_idx"],
            science_band,
        )

    def _apply_jax(self) -> None:
        """Convert data arrays to the backend set by initialise."""
        if self._xp is np:
            return
        self._freq_sci = self._xp.asarray(self._freq_sci)
        self._data_arr = self._xp.asarray(self._data_arr)
        if hasattr(self, "_mask"):
            self._mask = self._xp.asarray(self._mask)

    def setup_model(self) -> None:
        """Build the noise model, priors, and mask."""
        raise NotImplementedError

    def _setup_likelihood(self) -> None:
        """Build a params-only log-likelihood and JIT it when configured."""
        xp_arg = self._xp

        def like_fn(parameters: Any) -> Any:
            return log_likelihood(
                parameters,
                self._freq_sci,
                self._data_arr,
                self._model,
                self._N,
                self._delta_t,
                mask=getattr(self, "_mask", None),
                xp=xp_arg,
            )

        if self.config["general"]["use_jax"]:
            import jax

            like_fn = jax.jit(like_fn)
            _logger.info("JAX JIT likelihood compiled")
        self._log_likelihood = like_fn

    def initialise(self) -> None:
        """Load data, build model, and prepare for sampling."""
        self._load_data()
        if self.config["general"]["use_jax"]:
            import jax

            jax.config.update(
                "jax_enable_x64", True
            )  # must precede all JAX array creation
            import jax.numpy as jnp

            self._xp = jnp
            _logger.info("JAX x64 enabled")
        else:
            self._xp = np
        self.setup_model()
        self._apply_jax()
        self._setup_likelihood()
        method = self.config["inference"]["method"]
        options = self.config["inference"].get(method, {})
        self._inference = Inference(method=method, options=options)
        _logger.info(f"Model setup complete — {len(self._x0)} free parameters")

    def run(self) -> Any:
        """Run the configured inference backend."""
        _logger.info(
            f"[segment {self.config['segment_idx']}] Running inference "
            f"({self._inference.method})"
        )
        self.inference_result = self._inference.run(
            log_likelihood=self._log_likelihood,
            x0=getattr(self, "_x0", None),
            bounds=getattr(self, "_bounds", None),
            param_names=getattr(self, "_param_names", None),
            freq_sci=self._freq_sci,
            data_arr=self._data_arr,
            model=self._model,
            N=self._N,
            delta_t=self._delta_t,
            mask=getattr(self, "_mask", None),
            xp=self._xp,
        )
        _logger.info(f"[segment {self.config['segment_idx']}] Inference complete")
        return self.inference_result

    def save(self) -> None:
        """Save unified inference result for this segment."""
        output_file = self.config.get("result_file") or self.config.get("samples_file")
        if output_file is None:
            output_file = Path(self.config["general"]["output_directory"]) / (
                f"segment_{self.config['segment_idx']}.h5"
            )
        else:
            output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        write_inference_result(str(output_file), self._metadata, self.inference_result)
        _logger.info(f"Results saved → {output_file}")


class ModelledPipeline(Pipeline):
    """Modelled noise pipeline for a single data segment.

    Models OMS and TMA noise as splines, propagates through SEGWO to predict
    the XYZ covariance, and fits the model to the data via the Whittle
    log-likelihood.

    """

    def setup_model(self) -> None:
        """Build spline knots, TDI noise model, priors, and mask."""
        model_cfg = self.config["modelled"]
        science_band_cfg = model_cfg["science_band"]
        science_band = (science_band_cfg["f_min"], science_band_cfg["f_max"])

        knots_cfg = model_cfg.get("knots", {})
        mask_cfg = model_cfg.get("mask", {})
        knots = build_knots(
            self._freq_sci,
            science_band=science_band,
            instru_cfg=model_cfg.get("instrument"),
            n_oms_knots=int(knots_cfg.get("n_oms_knots", 8)),
        )
        self._model = TDI2NoiseModel(
            self._freq_sci,
            self._ltts,
            knots,
            t0=self._t0,
            xp=self._xp,
        )

        tma, oms = knots["tma"], knots["oms"]
        n_free_tma = int((~tma["ghost_mask"]).sum())
        n_ghost_tma = int(tma["ghost_mask"].sum())
        n_free_oms = int((~oms["ghost_mask"]).sum())
        n_ghost_oms = int(oms["ghost_mask"].sum())
        _logger.info(
            f"Knots: {n_free_tma} TMA free + {n_ghost_tma} ghost, "
            f"{n_free_oms} OMS free + {n_ghost_oms} ghost"
        )

        self._x0 = np.concatenate(
            [
                tma["log10_value"][~tma["ghost_mask"]],
                oms["log10_value"][~oms["ghost_mask"]],
            ]
        )
        C_init = self._model(self._freq_sci, self._x0)
        self._mask = build_likelihood_mask(
            self._freq_sci,
            C_init,
            n_buffer=int(mask_cfg.get("n_buffer", 100)),
            min_null_depth=float(mask_cfg.get("min_null_depth", 1e2)),
            min_null_depth_cross=float(mask_cfg.get("min_null_depth_cross", 10.0)),
            cluster_tolerance=int(mask_cfg.get("cluster_tolerance", 10)),
            search_window=int(mask_cfg.get("search_window", 20)),
        )
        _logger.info(
            f"Likelihood mask: {int(self._mask.sum())}/{len(self._freq_sci)} bins active"
        )
        self._knots = knots
        prior_width = float(self.config["prior"]["width_dex"])
        self._bounds, _ = build_bounds(
            knots,
            prior_width_dominant=prior_width,
            prior_width_subdominant=prior_width,
        )

        n_tma = int((~tma["ghost_mask"]).sum())
        n_oms = int((~oms["ghost_mask"]).sum())
        self._param_names = [f"tma_{idx}" for idx in range(n_tma)] + [
            f"oms_{idx}" for idx in range(n_oms)
        ]
        ltts_at_t0 = _interpolate_ltts(self._ltts, self._t0)[0]  # (6,)
        self._metadata = InferenceMetadata(
            model="modelled",
            segment_idx=int(self.config["segment_idx"]),
            science_band=[float(science_band[0]), float(science_band[1])],
            knots={
                "tma_freq": tma["freq"],
                "tma_ghost_mask": tma["ghost_mask"].astype(int),
                "tma_log10_value": tma["log10_value"],
                "oms_freq": oms["freq"],
                "oms_ghost_mask": oms["ghost_mask"].astype(int),
                "oms_log10_value": oms["log10_value"],
                "ltts": ltts_at_t0,
                "t0": float(self._t0),
            },
        )


class UnmodelledPipeline(Pipeline):
    """Unmodelled noise pipeline for a single data segment.

    Fits splines directly in XYZ space with inverted Lorentzians at the TDI
    turning points.

    Not yet implemented.
    """

    def setup_model(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")

    def save(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")


_PIPELINE_TYPES["modelled"] = ModelledPipeline
_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
