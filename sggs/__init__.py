"""Repo-root compatibility package for SGGS.

This repository stores the installable SGGS package under ``sggs/sggs``.
When running from the repository root, this module extends the package search
path so imports like ``import sggs.config`` resolve without PYTHONPATH hacks.
"""

from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)  # type: ignore[name-defined]

_inner_pkg = Path(__file__).resolve().parent / "sggs"
if _inner_pkg.is_dir():
    inner_path = str(_inner_pkg)
    if inner_path not in __path__:
        __path__.append(inner_path)

try:
    from .sggs import __version__
except Exception:  # pragma: no cover - compatibility fallback
    __version__ = "0.1.0"
