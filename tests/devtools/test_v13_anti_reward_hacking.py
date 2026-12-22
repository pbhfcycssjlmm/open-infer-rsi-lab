# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for V1.3 anti-reward-hacking & image-repro SDK features."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ascend_vllm.devtools.bench import (
    BenchRunConfig,
    audit_output_quality,
    compare_bench_runs,
    load_bench_arms,
    load_bench_proof,
    run_serving_bench,
)
from ascend_vllm.devtools.ops import (
    build_bundle_manifest,
    check_image_immutability,
    verify_release_bundle,
)
from ascend_vllm.devtools.verify import (
    FiniteBettingCS,
    evaluate_mme_gate,
    evaluate_sequential_agreement,
)


class TestV13AntiRewardHacking(unittest.TestCase):
    def test_finite_betting_cs_exact_collapse_and_decisions(self) -> None:
        cs = FiniteBettingCS(population_size=10, alpha="0.05")
        for v in [1] * 8 + [0] * 2:
            cs.append(v)
        lo, hi = cs.interval()
        self.assertEqual(float(lo), 0.8)
        self.assertEqual(float(hi), 0.8)

        res_pass = evaluate_sequential_agreement([1] * 285 + [0] * 15, population_size=2374, alpha=0.01, floor_rate=0.90)
        self.assertEqual(res_pass["decision"], "PASS")
        self.assertGreaterEqual(res_pass["lower_bound"], 0.90)

        res_fail = evaluate_sequential_agreement([1] * 120 + [0] * 80, population_size=2374, alpha=0.01, floor_rate=0.90)
        self.assertEqual(res_fail["decision"], "FAIL")
        self.assertLess(res_fail["upper_bound"], 0.90)

        res_inc = evaluate_sequential_agreement([1] * 18 + [0] * 2, population_size=2374, alpha=0.01, floor_rate=0.90)
        self.assertEqual(res_inc["decision"], "INCONCLUSIVE")

    def test_mme_gate_sequential_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cand_p = Path(td) / "cand.jsonl"
            ref_p = Path(td) / "ref.jsonl"
            c_lines, r_lines = [], []
            for i in range(300):
                ans = "Yes" if i < 290 else "No"
                c_lines.append(json.dumps({"sample_id": f"q_{i}", "raw_text": ans}))
                r_lines.append(json.dumps({"sample_id": f"q_{i}", "raw_text": "Yes"}))
            cand_p.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
            ref_p.write_text("\n".join(r_lines) + "\n", encoding="utf-8")
            rep = evaluate_mme_gate(
                total_score=2184.0,
                errors=0,
                cand_preds_path=cand_p,
                ref_preds_path=ref_p,
                sequential=True,
                alpha=0.01,
            )
            self.assertEqual(int(rep.exit_code), 0)
            self.assertEqual(rep.data["sequential_cs"]["decision"], "PASS")

    def test_bench_run_proof_concurrent_warmup_and_drift_probe(self) -> None:
        warm_calls: list[int] = []

        def fake_req(cfg: BenchRunConfig, item: dict) -> dict:
            warm_calls.append(1)
            return {"ok": True, "out_tokens": 64, "ttft_ms": 25.0, "wall_ms": 100.0, "text": "Clean distinct response " + str(len(warm_calls))}

        cfg = BenchRunConfig(
            base_url="http://127.0.0.1:9999",
            model="qwen4-35b-a3b",
            arm="base",
            host_profile="320vcpu_a3_910c",
            concurrencies=(2,),
            num_requests_per_c=2,
            dies=4,
            warmup_requests=4,
            warmup_concurrency=0,
            commit_sha="abc1234",
            image_digest="sha256:fd7cf649",
        )
        rep = run_serving_bench(cfg, health_fn=lambda _: True, metrics_fn=lambda _: {}, request_fn=fake_req)
        self.assertEqual(int(rep.exit_code), 0)
        self.assertEqual(len(warm_calls), 6)  # 4 warmup + 2 measured
        self.assertIn("proof", rep.data)
        self.assertEqual(len(rep.data["proof"]["harness_sha256"]), 64)
        self.assertEqual(rep.data["output_quality"]["degenerate_count"], 0)

        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "a.json", Path(td) / "b.json"
            p1.write_text(rep.to_json(), encoding="utf-8")
            mutated = json.loads(rep.to_json())
            mutated["data"]["proof"]["harness_sha256"] = "0" * 64
            p2.write_text(json.dumps(mutated), encoding="utf-8")
            cmp_block = compare_bench_runs(
                load_bench_arms(p1), load_bench_arms(p2),
                baseline_proof=load_bench_proof(p1), candidate_proof=load_bench_proof(p2),
            )
            self.assertEqual(int(cmp_block.exit_code), 2)
            cmp_allow = compare_bench_runs(
                load_bench_arms(p1), load_bench_arms(p2),
                baseline_proof=load_bench_proof(p1), candidate_proof=load_bench_proof(p2),
                allow_harness_diff=True,
            )
            self.assertEqual(int(cmp_allow.exit_code), 1)

    def test_output_quality_and_mutable_image_guards(self) -> None:
        q = audit_output_quality(["", "broken\ufffdtext", "alpha beta gamma delta " * 7, "normal valid text"])
        self.assertEqual(q["empty"], 1)
        self.assertEqual(q["corrupted"], 1)
        self.assertEqual(q["repetitive"], 1)
        self.assertEqual(q["degenerate_count"], 3)

        self.assertEqual(check_image_immutability("quay.io/ascend/vllm-ascend:nightly-main-a3").severity.value, "error")
        self.assertEqual(check_image_immutability("quay.io/ascend/vllm-ascend:latest").severity.value, "error")
        self.assertEqual(
            check_image_immutability("quay.io/ascend/vllm-ascend:nightly-main-a3@sha256:" + "a" * 64).severity.value,
            "ok",
        )
        self.assertEqual(check_image_immutability("quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3").severity.value, "ok")


if __name__ == "__main__":
    unittest.main()
