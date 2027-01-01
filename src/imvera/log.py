"""Logging setup. Logs go to stderr so stdout carries only command output (reports, JSON)."""

import logging
import sys

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(level: int | str) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr, force=True)
    # Alembic logs every migration step, and the AI API client (openai, over httpx2) every
    # request, at INFO; that is noise for a CLI run.
    for name in ("alembic", "openai", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger().level))
