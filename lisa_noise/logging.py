# Licensed under an apache style license -- see LICENSE.md
"""Centralised logging configuration for the lisa-noise package.

All modules obtain their logger via ``get_logger(name)`` and emit to the
``lisa_noise`` hierarchy.  No output is produced unless ``setup_logging`` is
called (e.g. when ``--verbose`` is passed on the CLI).
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger in the ``lisa_noise`` namespace."""
    return logging.getLogger(f"lisa_noise.{name}")


def setup_logging(verbose: bool) -> None:
    """Attach a StreamHandler to the root lisa_noise logger.

    Called once from the CLI entry point.  Safe to call multiple times.

    Parameters
    ----------
    verbose : bool
        If False this is a no-op and all log output remains suppressed.
    """
    if not verbose:
        return
    root = logging.getLogger("lisa_noise")
    if root.handlers:
        return  # already configured
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)
