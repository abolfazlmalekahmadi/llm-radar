from __future__ import annotations

import logging

from .config import get_settings


def setup_logging() -> None:
    """Structured-ish console logging. JSON shaping is left to the deploy layer."""
    level = getattr(logging, get_settings().log_level.upper(), logging.INFO)
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s :: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
