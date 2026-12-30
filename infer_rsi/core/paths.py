# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repository root path resolution helper for ``infer_rsi``."""

from __future__ import annotations

from pathlib import Path


def resolve_repo_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` (or this module) to find the repo root containing ``infer_rsi/``."""
    here = (start or Path(__file__)).resolve()
    for anc in (here, *here.parents):
        if (anc / "infer_rsi").is_dir() and (anc / "pyproject.toml").is_file():
            return anc
    return here.parents[2] if len(here.parents) > 2 else here.parent
