from __future__ import annotations
from typing import Any
import numpy as np
from lisa_noise.inference.dataclasses import InferenceData
from lisa_noise.logging import get_logger

_logger = get_logger("inference")


class Inference:
    """
    The class selects the configured method (MLE or sampler)
    """

    def __init__(self, method: str, options: dict[str, Any] | None = None) -> None:
        self.method = method
        self.options = options or {}

    def run(self, **kwargs: Any) -> InferenceData:
        """Run inference for the configured method."""
        if self.method == "mle":
            return self._run_mle(**kwargs)
        if self.method == "sampler":
            return self._run_sampler(**kwargs)
        raise ValueError(
            f"Unknown inference method {self.method!r}. Supported: 'mle', 'sampler'."
        )

    # Keys only valid for the single strategy — stripped when using zoom.
    _SINGLE_ONLY_KEYS = {"from_prior"}
    # Keys only valid for zoom — stripped when using the single strategy.
    _ZOOM_KEYS = {"n_rounds", "n_starts", "zoom_factor", "top_k", "polish_tol"}

    def _run_mle(self, **kwargs: Any) -> InferenceData:
        """Run MLE optimisation and return ``InferenceData``.

        Dispatches to ``find_mle_zoom`` (strategy='zoom', default) or
        ``find_mle`` (strategy='single') based on ``inference.mle.strategy``
        in the config.
        """
        from lisa_noise.inference.mle import find_mle, find_mle_zoom

        opts = dict(self.options)
        strategy = opts.pop("strategy", "zoom")
        n_params = len(kwargs["bounds"][0])

        if strategy == "single":
            # Fast single-start from the parametric seed.
            single_opts = {k: v for k, v in opts.items() if k not in self._ZOOM_KEYS}
            _logger.info(
                f"Running MLE (find_mle, single-start) — {n_params} free parameters"
            )
            result = find_mle(
                kwargs["log_likelihood"],
                kwargs["x0"],
                kwargs["bounds"],
                **single_opts,
            )
        else:
            # Multi-round zooming search (default).
            zoom_opts = {
                k: v for k, v in opts.items() if k not in self._SINGLE_ONLY_KEYS
            }
            _logger.info(f"Running MLE (find_mle_zoom) — {n_params} free parameters")
            result = find_mle_zoom(
                kwargs["log_likelihood"],
                kwargs["bounds"],
                **zoom_opts,
            )

        _logger.info(
            f"MLE complete: converged={result.converged}, "
            f"nit={result.nit}, logL={result.log_likelihood:.4f}"
        )
        return InferenceData(
            method="mle",
            MLE=_params_to_dict(np.asarray(result.x), kwargs.get("param_names")),
            diagnostics={
                "converged": bool(result.converged),
                "nit": int(result.nit),
                "log_likelihood": float(result.log_likelihood),
            },
        )

    def _run_sampler(self, **kwargs: Any) -> InferenceData:
        """Run sampler backend and return ``InferenceData``.

        The sampler module is intentionally behind one adapter entry point.
        """
        raise NotImplementedError("Sampler backend not yet implemented.")


def _params_to_dict(params: np.ndarray, names: list[str] | None) -> dict[str, float]:
    """Convert parameter vector to a named dict."""
    params = np.asarray(params, dtype=float).ravel()
    if not names:
        names = [f"param_{idx}" for idx in range(params.size)]
    return {name: float(params[idx]) for idx, name in enumerate(names)}
