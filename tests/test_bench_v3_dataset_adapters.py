# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Benchmark v3 zero-dependency dataset adapters (`dataset_adapters.py`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from infer_rsi.bench.dataset_adapters import (
    build_cockpit_multiturn_jsonl,
    build_nhtsa_cold_longctx_jsonl,
    build_nhtsa_hot_rag_jsonl,
    convert_bfcl_to_fc_jsonl,
    convert_manual_to_rag_jsonl,
    convert_sharegpt_to_multiturn_jsonl,
    fetch_nhtsa_public_records,
)
from infer_rsi.bench.real_workloads import (
    load_function_call_jsonl,
    load_multiturn_chat_jsonl,
    load_rag_prefix_jsonl,
)


class TestBenchV3DatasetAdapters(unittest.TestCase):
    def test_sharegpt_conversations_and_messages_with_bad_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sharegpt.jsonl"
            dst = Path(td) / "out_mt.jsonl"
            src.write_text(
                "\n".join([
                    json.dumps({
                        "id": "conv-1",
                        "conversations": [
                            {"from": "system", "value": "You are helpful."},
                            {"from": "human", "value": "Hello"},
                            {"from": "gpt", "value": "Hi there!"},
                        ],
                    }),
                    "{malformed json line",
                    json.dumps({"id": "empty-conv", "conversations": []}),
                    json.dumps({
                        "session_id": "conv-2",
                        "messages": [
                            {"role": "user", "content": "Explain KV cache."},
                            {"role": "assistant", "content": "KV cache stores attention keys and values."},
                        ],
                        "max_tokens": 512,
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            rep = convert_sharegpt_to_multiturn_jsonl(src, dst, max_items=10)
            self.assertEqual(rep["written"], 2)
            self.assertEqual(rep["skipped"], 2)
            loaded = load_multiturn_chat_jsonl(dst, limit=10)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["session_id"], "conv-1")
            self.assertEqual([m["role"] for m in loaded[0]["messages"]], ["system", "user", "assistant"])
            self.assertEqual(loaded[0]["messages"][0]["content"], "You are helpful.")
            self.assertEqual(loaded[1]["max_tokens"], 512)

    def test_bfcl_json_and_jsonl_ground_truth_and_skip_bad(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "bfcl.jsonl"
            dst = Path(td) / "out_fc.jsonl"
            src.write_text(
                "\n".join([
                    json.dumps({
                        "id": "simple_0",
                        "question": [[{"role": "user", "content": "Set cabin temperature to 22C."}]],
                        "ground_truth": [{"set_climate": {"temp_c": [22]}}],
                    }),
                    "not-json",
                    json.dumps({"id": "missing_gt", "question": "No ground truth"}),
                    json.dumps({
                        "id": "simple_1",
                        "prompt": "Check tire pressure.",
                        "ground_truth": ["get_tire_pressure(axle='front')"],
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            rep = convert_bfcl_to_fc_jsonl(src, dst, max_items=10)
            self.assertEqual(rep["written"], 2)
            self.assertEqual(rep["skipped"], 2)
            loaded = load_function_call_jsonl(dst, limit=10)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]["prompt"], "Set cabin temperature to 22C.")
            self.assertEqual(loaded[0]["expected_tool_call"]["expected_tools"], ["set_climate"])
            self.assertEqual(loaded[0]["expected_tool_call"]["required_args"]["temp_c"], 22)
            self.assertEqual(loaded[1]["expected_tool_call"]["expected_tools"], ["get_tire_pressure"])

    def test_manual_to_rag_zero_byte0_salt_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "manual.md"
            dst = Path(td) / "out_rag.jsonl"
            header = "Vehicle Safety & Thermal Management Manual\nRule 1: Never override high-voltage interlock.\n"
            body = "\n\n".join(f"Section {i}: Battery thermal procedure step {i}." for i in range(1, 6))
            src.write_text(header + "\n" + body, encoding="utf-8")

            rep = convert_manual_to_rag_jsonl(src, dst, shared_prefix_chars=len(header), max_items=4)
            self.assertEqual(rep["written"], 4)
            rows = [json.loads(ln) for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 4)
            # Zero byte-0 salt invariant: every row starts with the exact identical shared_prefix.
            prefixes = {r["shared_prefix"] for r in rows}
            self.assertEqual(len(prefixes), 1)
            self.assertTrue(next(iter(prefixes)).startswith("Vehicle Safety & Thermal Management Manual"))
            # Roundtrip through real_workloads.load_rag_prefix_jsonl preserves byte-0 identity.
            loaded = load_rag_prefix_jsonl(dst, limit=10)
            self.assertEqual(len(loaded), 4)
            head_len = len(rows[0]["shared_prefix"])
            self.assertEqual(len({it["prompt"][:head_len] for it in loaded}), 1)

    def test_manual_jsonl_skips_malformed_and_preserves_shared_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "rag_raw.jsonl"
            dst = Path(td) / "rag_out.jsonl"
            src.write_text(
                "\n".join([
                    json.dumps({"shared_prefix": "SYSTEM_MANUAL_HEADER_V1", "retrieval_chunk": "C1", "question": "Q1"}),
                    "{bad",
                    json.dumps({"retrieval_chunk": "C2", "question": "Q2"}),
                ]) + "\n",
                encoding="utf-8",
            )
            rep = convert_manual_to_rag_jsonl(src, dst, shared_prefix_chars=128, max_items=10)
            self.assertEqual(rep["written"], 2)
            self.assertEqual(rep["skipped"], 1)
            rows = [json.loads(ln) for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows[0]["shared_prefix"], "SYSTEM_MANUAL_HEADER_V1")
            self.assertEqual(rows[1]["shared_prefix"], "SYSTEM_MANUAL_HEADER_V1")

    def _sample_nhtsa_payload(self) -> dict:
        recalls = [
            {
                "NHTSACampaignNumber": f"23V{100 + i:03d}000",
                "Make": "TESLA" if i % 2 == 0 else "FORD",
                "Model": "MODEL Y" if i % 2 == 0 else "MUSTANG MACH-E",
                "ModelYear": "2023",
                "Component": f"ELECTRICAL SYSTEM / ADAS MODULE {i}",
                "Summary": f"Recall bulletin #{i}: software or contactor fault in high-voltage battery and ADAS harness. " * 6,
                "Consequence": f"Loss of drive power or unexpected braking increases crash risk (#{i}).",
                "Remedy": f"Dealers or OTA will update firmware and replace contactor free of charge (#{i}).",
            }
            for i in range(18)
        ]
        complaints = [
            {
                "odiNumber": str(11500000 + i),
                "components": f"FORWARD COLLISION AVOIDANCE / BATTERY {i}",
                "dateOfIncident": f"2023-0{(i % 9) + 1}-15",
                "crash": (i % 7 == 0),
                "fire": False,
                "summary": f"Owner report #{i}: while cruising at 65 mph the vehicle triggered phantom braking and HV alert. " * 6,
            }
            for i in range(24)
        ]
        return {"recalls": recalls, "complaints": complaints}

    def test_nhtsa_cold_longctx_zero_prefix_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "cold_longctx.jsonl"
            rep = build_nhtsa_cold_longctx_jsonl(
                self._sample_nhtsa_payload(), dst, count=8, target_chars=16500, seed=20261231
            )
            self.assertEqual(rep["written"], 8)
            self.assertGreaterEqual(rep["min_chars"], 16000)
            rows = [json.loads(ln) for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 8)
            # 0% byte-0 prefix overlap across unique case files.
            heads = {r["prompt"][:80] for r in rows}
            self.assertEqual(len(heads), 8)
            self.assertTrue(all(r["source"] == "nhtsa_public_domain_17usc105" for r in rows))

    def test_nhtsa_hot_rag_zero_byte0_salt_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "hot_rag.jsonl"
            rep = build_nhtsa_hot_rag_jsonl(
                self._sample_nhtsa_payload(), dst, count=10, shared_prefix_chars=4000, seed=20261231
            )
            self.assertEqual(rep["written"], 10)
            rows = [json.loads(ln) for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # 100% identical byte-0 shared_prefix (zero byte-0 salt).
            self.assertEqual(len({r["shared_prefix"] for r in rows}), 1)
            self.assertGreater(len(rows[0]["shared_prefix"]), 1000)
            # Distinct owner complaints at tail.
            self.assertEqual(len({r["retrieval_chunk"] for r in rows}), 10)
            loaded = load_rag_prefix_jsonl(dst, limit=10)
            self.assertEqual(len(loaded), 10)
            plen = len(rows[0]["shared_prefix"])
            self.assertEqual(len({it["prompt"][:plen] for it in loaded}), 1)

    def test_cockpit_multiturn_covesa_vss_and_d_gear_safety_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "cockpit_multiturn.jsonl"
            rep = build_cockpit_multiturn_jsonl(dst, count=8, seed=20261231)
            self.assertEqual(rep["written"], 8)
            loaded = load_multiturn_chat_jsonl(dst, limit=8)
            self.assertEqual(len(loaded), 8)
            # System prompt byte-0 identical; contains COVESA VSS & D-gear refusal; zero ShareGPT coding.
            sys_prompts = {it["messages"][0]["content"] for it in loaded}
            self.assertEqual(len(sys_prompts), 1)
            all_text = "\n".join(m["content"] for it in loaded for m in it["messages"])
            self.assertIn("Vehicle.", all_text)
            self.assertIn("D 档", all_text)
            self.assertNotIn("def ", all_text)

    def test_nhtsa_default_lengths_match_8k_and_16k_tokens(self) -> None:
        import inspect

        self.assertEqual(inspect.signature(build_nhtsa_hot_rag_jsonl).parameters["shared_prefix_chars"].default, 35000)
        self.assertEqual(inspect.signature(build_nhtsa_cold_longctx_jsonl).parameters["target_chars"].default, 70000)
        with tempfile.TemporaryDirectory() as td:
            c_rep = build_nhtsa_cold_longctx_jsonl(
                self._sample_nhtsa_payload(), Path(td) / "c.jsonl", count=2, seed=20261231
            )
            r_rep = build_nhtsa_hot_rag_jsonl(
                self._sample_nhtsa_payload(), Path(td) / "r.jsonl", count=2, seed=20261231
            )
            self.assertIn("est_avg_tokens", c_rep)
            self.assertIn("est_shared_prefix_tokens", r_rep)
            self.assertIn("recall_bulletins", r_rep)

    def test_fetch_nhtsa_public_records_offline_mock(self) -> None:
        from unittest import mock

        sample = self._sample_nhtsa_payload()
        with tempfile.TemporaryDirectory() as td:
            out_raw = Path(td) / "raw_records.json"
            with mock.patch(
                "infer_rsi.bench.dataset_adapters._fetch_nhtsa_json",
                side_effect=[sample["recalls"][:2], sample["complaints"][:3]],
            ):
                rep = fetch_nhtsa_public_records([("TESLA", "MODEL Y", 2023)], out_raw_path=out_raw)
            self.assertEqual(rep["recalls"], 2)
            self.assertEqual(rep["complaints"], 3)
            saved = json.loads(out_raw.read_text(encoding="utf-8"))
            self.assertEqual(saved["license"], "US Federal Public Domain (17 U.S.C. § 105)")


if __name__ == "__main__":
    unittest.main()
