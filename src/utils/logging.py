# src/utils/logging.py
"""Project-wide logging.

Every Python entry point under `src/` should call `get_logger(__name__)` once
near the top of the module. The helper attaches:

- a stderr handler at INFO level for interactive feedback;
- a file handler that appends to `logs/<group>/YYYYMMDD_<leaf>.log`, where
  `<group>` is the second segment of the dotted module path (e.g. `data` for
  `src.data.fetch_fires`) and `<leaf>` is the script's leaf name.

Repeat calls with the same `name` are idempotent; handlers are not duplicated.
Set the environment variable `CERRADO_DISABLE_FILE_LOG=1` to skip the file
handler (used by tests).
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = REPO_ROOT / "logs"
DEFAULT_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured: dict[str, logging.Logger] = {}


def _module_group_and_leaf(module_name: str) -> tuple[str, str]:
    parts = [p for p in module_name.split(".") if p]
    if not parts:
        return "misc", "root"
    if parts[0] == "src" and len(parts) >= 3:
        return parts[1], parts[-1]
    if parts[0] == "src" and len(parts) == 2:
        return parts[1], parts[1]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    return "misc", parts[0]


def _file_handler(group: str, leaf: str) -> logging.FileHandler:
    log_dir = LOGS_DIR / group
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    path = log_dir / f"{stamp}_{leaf}.log"
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    handler.setLevel(DEFAULT_LEVEL)
    return handler


def get_logger(name: str) -> logging.Logger:
    """Return a project-configured logger for `name` (typically `__name__`)."""
    if name in _configured:
        return _configured[name]

    logger = logging.getLogger(name)
    logger.setLevel(DEFAULT_LEVEL)
    logger.propagate = False

    if not logger.handlers:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        stream.setLevel(DEFAULT_LEVEL)
        logger.addHandler(stream)

        if os.environ.get("CERRADO_DISABLE_FILE_LOG", "0") != "1":
            group, leaf = _module_group_and_leaf(name)
            logger.addHandler(_file_handler(group, leaf))

    _configured[name] = logger
    return logger
