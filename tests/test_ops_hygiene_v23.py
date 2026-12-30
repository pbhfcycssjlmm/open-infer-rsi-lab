# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for V2.3 launcher hygiene (INFER-RSI-E011) and post-capture static-kernel stall audit (INFER-RSI-E012)."""

import subprocess
import unittest
from pathlib import Path

from infer_rsi.ops import (
    audit_decode_runtime_log,
    audit_launcher_script,
    audit_reasoning_parser_config,
)
from infer_rsi.testing import BUILTIN_POSTMORTEM_CASES, run_red_green_selftest


class TestOpsHygieneV23(unittest.TestCase):
    def test_launcher_audit_blocks_sigkill_fuser_and_card_reset(self) -> None:
        bad = "pkill -9 -f vllm\nfuser -k /mnt/sfs\nnpu-smi set -t reset -i 0\n"
        rep = audit_launcher_script(bad, label="bad.sh")
        self.assertEqual(int(rep.exit_code), 2)
        err_codes = [f.code for f in rep.findings if f.severity.value == "error"]
        self.assertEqual(err_codes, ["INFER-RSI-E011", "INFER-RSI-E011", "INFER-RSI-E011"])

    def test_launcher_audit_passes_graceful_cleanup(self) -> None:
        good = "#!/usr/bin/env bash\ndocker stop lzp-w2-demo\npkill -TERM -f vllm\n"
        rep = audit_launcher_script(good, label="good.sh")
        self.assertEqual(int(rep.exit_code), 0)

    def test_launcher_audit_blocks_unguarded_pkill_var_and_allows_guarded(self) -> None:
        bad = "#!/usr/bin/env bash\npkill -f \"port $PORT\"\n"
        rep_bad = audit_launcher_script(bad, label="restart_p.sh")
        self.assertEqual(int(rep_bad.exit_code), 2)
        self.assertEqual([f.code for f in rep_bad.findings if f.severity.value == "error"], ["INFER-RSI-E011"])

        good = "#!/usr/bin/env bash\nset -euo pipefail\n[[ \"$PORT\" =~ ^[0-9]{4,5}$ ]] || exit 2\npkill -TERM -f \"--port $PORT\"\n"
        rep_good = audit_launcher_script(good, label="safe_restart_p.sh")
        self.assertEqual(int(rep_good.exit_code), 0)

    def test_decode_log_audit_flags_post_capture_compile_only(self) -> None:
        clean_log = (
            "[op_compiler] static kernel compile start\n"
            "[op_compiler] static kernel compile success\n"
            "Frozen npugraph_ex static kernel compilation after graph capture (3 graph(s) disarmed).\n"
            'INFO: 127.0.0.1:50000 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
        )
        ok_rep = audit_decode_runtime_log(clean_log, label="o9b_decode.log")
        self.assertEqual(int(ok_rep.exit_code), 0)
        self.assertEqual(ok_rep.data["post_capture_compiles"], 0)

        bad_log = clean_log + "[op_compiler] static kernel compile start\n"
        bad_rep = audit_decode_runtime_log(bad_log, label="o9_decode.log")
        self.assertEqual(int(bad_rep.exit_code), 2)
        self.assertEqual(bad_rep.data["post_capture_compiles"], 1)
        self.assertEqual([f.code for f in bad_rep.findings if f.severity.value == "error"], ["INFER-RSI-E012"])

    def test_red_023_through_025_registered_and_passing(self) -> None:
        target = [c for c in BUILTIN_POSTMORTEM_CASES if c.case_id in ("RED-023", "RED-024", "RED-025")]
        self.assertEqual(len(target), 3)
        rep = run_red_green_selftest(cases=target)
        self.assertTrue(rep.all_passed)
        self.assertEqual(len(rep.outcomes), 3)

    def test_reasoning_parser_audit_flags_special_think_tokens_without_parser(self) -> None:
        tok_cfg = {
            "added_tokens_decoder": {
                "248068": {"content": "<think>", "special": True},
                "248069": {"content": "</think>", "special": True},
            }
        }
        bad = audit_reasoning_parser_config(tok_cfg, reasoning_parser="", enable_thinking=True, label="o17")
        self.assertEqual(int(bad.exit_code), 2)
        self.assertEqual([f.code for f in bad.findings if f.severity.value == "error"], ["INFER-RSI-E013"])
        good = audit_reasoning_parser_config(tok_cfg, reasoning_parser="qwen3", enable_thinking=True, label="o17b")
        self.assertEqual(int(good.exit_code), 0)
        off = audit_reasoning_parser_config(tok_cfg, reasoning_parser="", enable_thinking=False, label="g0")
        self.assertEqual(int(off.exit_code), 0)

    def test_local_private_is_gitignored_and_never_tracked(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".local_private/", gitignore)
        tracked = subprocess.check_output(
            ["git", "-C", str(repo_root), "ls-files", ".local_private"],
            text=True,
        ).strip()
        self.assertEqual(tracked, "", f".local_private/ must never be tracked by git: {tracked}")


if __name__ == "__main__":
    unittest.main()
