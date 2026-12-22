# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone zero-dependency launcher for ``ascend_vllm.devtools`` (``mallm`` CLI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "2.1.0"


def _ensure_devtools_on_path() -> None:
    """Locate ``ascend_vllm/devtools`` when installed editably from ``sdk/mallm_devtools``."""
    env_root = os.getenv("MALLM_REPO_ROOT", "").strip()
    candidates = [
        Path(env_root) if env_root else None,
        Path(__file__).resolve().parents[3],
    ]
    for root in candidates:
        if root is not None and (root / "ascend_vllm" / "devtools" / "cli.py").is_file():
            root_str = str(root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return


def main(argv: list[str] | None = None) -> int:
    _ensure_devtools_on_path()
    from ascend_vllm.devtools.cli import main as _devtools_main

    return int(_devtools_main(argv))


__all__ = ["__version__", "main"]
