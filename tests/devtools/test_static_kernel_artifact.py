# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for pre-baked 3-tier static-kernel artifact SDK and silent warm-up gate."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ascend_vllm.devtools.ops import (
    build_warmup_config_template,
    list_warmup_profiles,
    pack_static_kernel_artifact,
    resolve_warmup_config,
    run_warmup_gate,
    unpack_static_kernel_artifact,
    verify_static_kernel_artifact,
)


class StaticKernelArtifactTests(unittest.TestCase):
    def _build_fake_source(self, root: Path) -> tuple[Path, Path, Path]:
        sk = root / "src_sk"
        cache_dir = sk / "static_kernel_cache"
        run_dir_a = sk / "ts20261220_pid100_outputs"
        run_dir_b = sk / "ts20261220_pid101_outputs"
        leaked_dir = sk / "ts20261220_pid999_outputs" / "999_opcompile"
        for d in (cache_dir, run_dir_a, run_dir_b, leaked_dir):
            d.mkdir(parents=True, exist_ok=True)
        run_a = run_dir_a / "static_kernel_a.run"
        run_b = run_dir_b / "static_kernel_b.run"
        run_a.write_bytes(b"#!/bin/sh\necho A\n" + b"X" * 4096)
        run_b.write_bytes(b"#!/bin/sh\necho B\n" + b"Y" * 4096)
        # Simulate leaked opcompile JSON bloat
        for i in range(25):
            (leaked_dir / f"Op_{i}.json").write_text("{" + '"pad":"' + "z" * 4096 + '"}', encoding="utf-8")
        # Hardcoded container absolute paths (mimics real npugraph_ex output)
        idx = {
            "hash_key_1": "/work/d0/static_kernel_compile_outputs/ts20261220_pid100_outputs/static_kernel_a.run",
            "hash_key_2": "/work/d0/static_kernel_compile_outputs/ts20261220_pid101_outputs/static_kernel_b.run",
        }
        (cache_dir / "CANN-9.3.0_Ascend910_9392.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
        vllm_c = root / "vllm_c"
        triton_c = root / "triton_c"
        (vllm_c / "torch_compile_cache").mkdir(parents=True)
        (vllm_c / "torch_compile_cache" / "graph.bin").write_bytes(b"GRAPH_AOT")
        triton_c.mkdir(parents=True)
        (triton_c / "kernel.cubin").write_bytes(b"TRITON_BIN")
        return sk, vllm_c, triton_c

    def test_pack_prune_verify_and_relocated_unpack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sk, vllm_c, triton_c = self._build_fake_source(root)
            arc = root / "qwen4_a3_mtp1_kv24g.tar.gz"
            res = pack_static_kernel_artifact(
                sk,
                arc,
                model_id="qwen4-35b-a3b",
                mtp_depth=1,
                kv_cache_memory_bytes=25769803776,
                kv_num_blocks=1750,
                capture_sizes=[1, 2, 4, 8, 16, 32, 64],
                vllm_cache_dir=vllm_c,
                triton_cache_dir=triton_c,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["active_run_count"], 2)
            self.assertEqual(res["index_entries"], 2)
            self.assertGreater(res["bloat_reduction_x"], 5.0)
            self.assertEqual(res["tiers"], ["tier1_static_kernel", "tier2_torch_compile", "tier3_triton"])

            # Verify manifest match passes
            ok_v = verify_static_kernel_artifact(
                arc,
                expected={
                    "cann_version": "9.3.0",
                    "device_name": "Ascend910_9392",
                    "mtp_depth": 1,
                    "kv_cache_memory_bytes": 25769803776,
                },
            )
            self.assertTrue(ok_v["ok"], ok_v["errors"])

            # Verify fail-fast on kv_cache_memory, mtp, dp_size, or vllm_plugins mismatch
            bad_v = verify_static_kernel_artifact(
                arc,
                expected={
                    "kv_cache_memory_bytes": 26718152192,
                    "mtp_depth": 2,
                    "dp_size": 4,
                    "vllm_plugins": "ascend,ascend_model",
                },
            )
            self.assertFalse(bad_v["ok"])
            self.assertEqual(len(bad_v["errors"]), 4)

            # Unpack into completely relocated path — omitting trailing static_kernel_compile_outputs auto-normalizes
            dst = root / "elastic_pod_42"
            unp = unpack_static_kernel_artifact(
                arc,
                dst,
                expected={"cann_version": "9.3.0", "mtp_depth": 1, "dp_size": 1, "tp_size": 1},
                container_sk_root="/elastic_mount",
            )
            self.assertTrue(unp["ok"], unp)
            self.assertEqual(unp["rewritten_entries"], 2)
            idx_out = json.loads(
                (dst / "static_kernel_compile_outputs" / "static_kernel_cache" / "CANN-9.3.0_Ascend910_9392.json").read_text(
                    encoding="utf-8"
                )
            )
            for val in idx_out.values():
                self.assertTrue(val.startswith("/elastic_mount/static_kernel_compile_outputs/runs/"))
            # Verify no leaked ts*_outputs copied
            self.assertFalse(list((dst / "static_kernel_compile_outputs").glob("ts*_outputs")))
            self.assertIsNotNone(unp["vllm_cache_dir"])
            self.assertIsNotNone(unp["triton_cache_dir"])


class WarmupGateTests(unittest.TestCase):
    def test_warmup_gate_cold_then_warm(self) -> None:
        calls = {"n": 0}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/healthcheck":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                calls["n"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"usage": {"completion_tokens": 8}}).encode("utf-8"))

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rep = run_warmup_gate(f"http://127.0.0.1:{port}", num_probes=4, concurrency=2, announce=False)
            self.assertTrue(rep["passed"])
            self.assertIn("SERVICE_WARMUP_START", rep["start_banner"])
            self.assertIn("预计约", rep["start_banner"])
            self.assertGreaterEqual(rep["estimated_duration_s"]["max_s"], rep["estimated_duration_s"]["min_s"])
            self.assertIn("SERVICE_WARMUP_READY", rep["ready_banner"])
            self.assertIn("预热统计", rep["completion_summary"])
            self.assertEqual(rep["errors"], 0)
            self.assertEqual(rep["num_probes_total"], 5)
            self.assertEqual(calls["n"], 5)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_warmup_gate_three_tier_profiles_and_custom_system_prompt(self) -> None:
        profs = list_warmup_profiles()
        self.assertTrue(
            {"default", "agent_rag", "mixed_chat", "cold_long_qa", "long_context_1m", "deep_thinking"}.issubset(profs)
        )
        tmpl = build_warmup_config_template("agent_rag")
        self.assertEqual(tmpl["profile"], "agent_rag")
        self.assertIn("多轮 Agent / RAG / 工具调用", tmpl["scenario_label"])
        # Legacy alias resolves cleanly to canonical customer-aligned profile
        self.assertEqual(build_warmup_config_template("coding_agent")["profile"], "agent_rag")

        received_msgs: list[list[dict]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_msgs.append(body["messages"])
                think = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking"))
                msg = {"role": "assistant", "content": "OK"}
                if think:
                    msg["reasoning_content"] = "step-by-step check"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"choices": [{"message": msg}], "usage": {"completion_tokens": 8}}).encode("utf-8")
                )

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                sp_file = root / "sys_prompt.txt"
                sp_file.write_text("You are an enterprise SRE coding copilot.", encoding="utf-8")
                cfg_file = root / "custom_warmup.json"
                cfg_file.write_text(
                    json.dumps(
                        {
                            "base_profile": "agent_rag",
                            "num_prefillers": 2,
                            "num_decoders": 2,
                            "concurrency": 2,
                            "buckets": [{"name": "repo_turn", "prompt_words": 32, "max_tokens": 16, "count": 2}],
                        }
                    ),
                    encoding="utf-8",
                )
                resolved = resolve_warmup_config(config_path=cfg_file, system_prompt_files=[sp_file])
                self.assertEqual(resolved["config_source"], "custom:custom_warmup.json")
                rep = run_warmup_gate(
                    f"http://127.0.0.1:{port}",
                    config_path=cfg_file,
                    system_prompt_files=[sp_file],
                )
                self.assertTrue(rep["passed"], rep)
                self.assertEqual(rep["customer_prefixes_warmed"], 1)
                sys_hits = [m for m in received_msgs if m and m[0].get("role") == "system"]
                self.assertEqual(len(sys_hits), 2)  # warmed across max(2P, 2D) slots

                # Specialized deep_thinking profile verifies reasoning_content split
                rep_r = run_warmup_gate(f"http://127.0.0.1:{port}", profile="deep_thinking")
                self.assertTrue(rep_r["passed"], rep_r)
                self.assertTrue(rep_r["reasoning_split_verified"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
