# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Domain-structured CLI entrypoint (``infer-rsi`` / ``python3 -m infer_rsi``)."""

from __future__ import annotations

import argparse
import os
import sys

from infer_rsi import __version__
from infer_rsi.cli.advise import register_advise_subparser
from infer_rsi.cli.audit import register_audit_subparser
from infer_rsi.cli.bench import register_bench_subparser
from infer_rsi.cli.elastic import register_elastic_subparser
from infer_rsi.cli.ops import register_ops_subparser
from infer_rsi.cli.spec import register_spec_subparser
from infer_rsi.cli.trace import register_trace_subparser
from infer_rsi.cli.verify import register_verify_subparser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infer-rsi",
        description="Open Infer RSI Lab — LLM inference optimization, benchmarking & operations CLI.",
    )
    parser.add_argument("--version", action="version", version=f"infer-rsi {__version__}")
    top = parser.add_subparsers(dest="domain", required=True)

    register_advise_subparser(top)
    register_audit_subparser(top)
    register_bench_subparser(top)
    register_spec_subparser(top)
    register_verify_subparser(top)
    register_trace_subparser(top)
    register_elastic_subparser(top)
    register_ops_subparser(top)
    return parser


def _main_impl(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("infer_rsi_cli", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    sys.exit(main())
