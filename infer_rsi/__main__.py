# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Module entrypoint for ``python -m infer_rsi``."""

import sys

from infer_rsi.cli import main

if __name__ == "__main__":
    sys.exit(main())
