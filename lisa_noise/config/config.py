"""YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

_CONFIG_DIR = Path(__file__).parent
_PACKAGE_DEFAULTS = [
    _CONFIG_DIR / "defaults.yaml",
    _CONFIG_DIR / "mojito_processor_defaults.yaml",
    _CONFIG_DIR.parent / "modelled" / "modelled_default.yaml",
    _CONFIG_DIR.parent / "unmodelled" / "unmodelled_default.yaml",
]


def load_config(*paths: str | Path) -> dict[str, Any]:
    """Load and merge config files on top of the package defaults.

    The merged package defaults act as the schema: every key a user config
    sets must already exist in the defaults. A typo or an unknown key is
    rejected with a clear error rather than being silently dropped (which would
    leave the run using a default value the user never intended).

    Parameters
    ----------
    *paths : str | Path
        User-supplied YAML config files, merged in order on top of defaults.

    Returns
    -------
    dict
        Plain Python dict; no OmegaConf types leak out. Relative
        ``general.input_file`` and ``general.output_directory`` are resolved
        against the directory of the last config file.

    Raises
    ------
    ValueError
        If a user config sets a key not defined in the package defaults.
    """
    schema = OmegaConf.merge(*[OmegaConf.load(p) for p in _PACKAGE_DEFAULTS])
    OmegaConf.set_struct(schema, True)
    try:
        merged = OmegaConf.merge(schema, *[OmegaConf.load(p) for p in paths])
    except OmegaConfBaseException as exc:
        raise ValueError(
            f"Invalid configuration: {exc}. This usually means a key is "
            "misspelled or not defined in the package defaults."
        ) from exc
    config: dict[str, Any] = OmegaConf.to_container(merged, resolve=True)  # type: ignore[assignment]
    if paths:
        config_dir = Path(paths[-1]).expanduser().resolve().parent
        _resolve_paths(config["general"], config_dir)
        _resolve_paths(config["unmodelled"], config_dir, keys=("cross_from",))
    return config


def _resolve_paths(
    section: dict[str, Any],
    config_dir: Path,
    keys: tuple[str, ...] = ("input_file", "output_directory"),
) -> None:
    """Make the paths of a config section absolute, relative to the config file.

    The same config then means the same files from any working directory
    (the submit host, a cluster job, ``collect``).
    """
    for key in keys:
        if section.get(key):
            path = Path(str(section[key])).expanduser()
            section[key] = str((config_dir / path).resolve())


def validate_config(config: dict[str, Any]) -> None:
    """Check required config fields and raise early with a clear message.

    Raises
    ------
    ValueError
        If a required field is missing or empty.
    """
    general = config.get("general", {})

    if not general.get("input_file"):
        raise ValueError("config.general.input_file is required and must not be empty.")

    output_dir = general.get("output_directory")
    if not output_dir:
        raise ValueError(
            "config.general.output_directory is required and must not be empty."
        )

    model = general.get("model")
    if not model:
        raise ValueError("config.general.model is required.")

    model_cfg = config.get(model)
    if not model_cfg:
        raise ValueError(f"config.{model} section is required for model {model!r}.")

    science_band = model_cfg.get("science_band")
    if (
        not science_band
        or not science_band.get("f_min")
        or not science_band.get("f_max")
    ):
        raise ValueError(f"config.{model}.science_band must define f_min and f_max.")

    if model == "unmodelled":
        _validate_unmodelled(config)


def _validate_unmodelled(config: dict[str, Any]) -> None:
    """Check the settings that only the unmodelled pipeline has."""
    cfg = config["unmodelled"]
    full = not cfg["blocked"] and not cfg["cross_from"]
    if full and config["inference"]["method"] != "mcmc":
        raise ValueError(
            "Fitting all terms at once (config.unmodelled.blocked: false without "
            "cross_from) requires inference.method: mcmc."
        )
    if config["general"].get("use_jax") and config["inference"]["method"] != "mle":
        raise ValueError(
            "The unmodelled pipeline supports general.use_jax with "
            "inference.method: mle only."
        )
    for key, allowed in {
        "basis": ("AET", "XYZ"),
        "processing": ("mojito", "pycbc"),
    }.items():
        if cfg[key] not in allowed:
            raise ValueError(f"config.unmodelled.{key} must be one of {allowed}.")
    if cfg["pycbc"]["alpha"] is not None and cfg["pycbc"]["taper_duration"] is not None:
        raise ValueError(
            "Set either alpha or taper_duration in config.unmodelled.pycbc, not both."
        )
    if cfg["n_ghost"] < 2 or cfg["n_ghost"] % 2:
        raise ValueError("config.unmodelled.n_ghost must be even and at least 2.")
    if not 0 <= cfg["n_lorentz"] <= 3:
        raise ValueError("config.unmodelled.n_lorentz must be between 0 and 3.")
    if cfg["blocked"] and cfg["cross_from"]:
        raise ValueError(
            "config.unmodelled.cross_from requires blocked: false; it fits the "
            "cross terms from the output of an earlier blocked run."
        )

    priors = cfg["priors"]
    if cfg["cross_from"]:
        required = ["coherency"]
    else:
        required = ["log_psd", "log_psd_ghost"]
        if not cfg["blocked"]:
            required.append("coherency")
    for key in required:
        prior = priors[key]
        if not prior or len(prior) != 2 or not prior[0] < prior[1]:
            raise ValueError(
                f"config.unmodelled.priors.{key} must be set to [lower, upper]."
            )
        if key != "coherency" and prior[0] <= 0:
            raise ValueError(
                f"config.unmodelled.priors.{key} holds PSD values, not their "
                "logarithm, so both bounds must be positive."
            )
