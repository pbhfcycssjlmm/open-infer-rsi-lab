# SPDX-License-Identifier: Apache-2.0
"""Allow `python3 -m infer_rsi.cli ...` invocation."""
from infer_rsi.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
