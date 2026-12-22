# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU tests for open-source Mooncake FAST'25 multi-turn Agent trace adapter."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ascend_vllm.devtools.bench.mooncake_trace_adapter import (
    analyze_agent_trace,
    load_mooncake_trace_jsonl,
    synthesize_replay_prompts,
)


class TestMooncakeTraceAdapter(unittest.TestCase):
    def test_load_analyze_and_synthesize_multiturn_fork_trace(self) -> None:
        # Simulates Mooncake FAST'25 toolagent_trace.jsonl: growing multi-turn + think-time + sub-agent fork
        rows = [
            {"timestamp": 1000, "input_length": 1024, "output_length": 64, "hash_ids": [10, 11]},
            {"timestamp": 6500, "input_length": 1536, "output_length": 80, "hash_ids": [10, 11, 12]},
            {"timestamp": 12000, "input_length": 2048, "output_length": 96, "hash_ids": [10, 11, 12, 13]},
            {"timestamp": 13000, "input_length": 2048, "output_length": 96, "hash_ids": [10, 11, 12, 14]},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "toolagent_trace.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            recs = load_mooncake_trace_jsonl(p)

        self.assertEqual(len(recs), 4)
        stats = analyze_agent_trace(recs, block_tokens=512)
        self.assertEqual(stats["unique_session_roots"], 1)
        self.assertEqual(stats["fork_parent_blocks"], 1)  # block (10,11,12) forks to 13 & 14
        self.assertGreater(stats["oracle_prefix_hit_rate"], 0.55)
        self.assertGreaterEqual(stats["p50_inter_turn_gap_ms"], 1000.0)

        prompts = synthesize_replay_prompts(recs, chars_per_block=64)
        # Turn 3 and forked Turn 4 share the exact 3-block prefix string
        self.assertTrue(prompts[2]["prompt"].startswith(prompts[1]["prompt"]))
        self.assertTrue(prompts[3]["prompt"].startswith(prompts[1]["prompt"]))
        self.assertNotEqual(prompts[2]["prompt"], prompts[3]["prompt"])


if __name__ == "__main__":
    unittest.main()
