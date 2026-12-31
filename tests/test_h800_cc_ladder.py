# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the registered NVIDIA H800 runner (`h800_cc_ladder.sh`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from infer_rsi.ops.run_archive import (
    audit_unregistered_scripts,
    load_script_registry,
    verify_registered_script,
    verify_run_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "infer_rsi" / "bench" / "runners" / "h800_cc_ladder.sh"


def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_mock_env(
    td: Path,
    *,
    busy_gpu_line: str = "",
    gpu_count: int = 8,
) -> tuple[dict[str, str], Path, Path, Path]:
    """Create isolated mock PATH (nvidia-smi, docker, curl, python3 spy) and fake rs_bin."""
    mock_bin = td / "mock_bin"
    mock_bin.mkdir(exist_ok=True)
    docker_log = td / "docker.log"
    spy_out = td / "ccv2_args.json"
    rs_bin = _write_executable(
        td / "mock_rs_bin",
        "#!/usr/bin/env bash\n"
        "echo \"RS_ARGS:$*\" > \"${RS_ARGS_LOG:-/dev/null}\"\n"
        "sleep 60\n",
    )
    gpu_lines = "\n".join(f"{i}, GPU-00000000-0000-0000-0000-{i:012d}" for i in range(gpu_count))
    _write_executable(
        mock_bin / "nvidia-smi",
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"--query-gpu=index,uuid\"* ]]; then\n"
        f"  cat <<'EOF'\n{gpu_lines}\nEOF\n"
        "elif [[ \"$*\" == *\"--query-compute-apps\"* ]]; then\n"
        + (f"  echo '{busy_gpu_line}'\n" if busy_gpu_line else "  true\n")
        + "fi\n",
    )
    _write_executable(
        mock_bin / "docker",
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(docker_log)!r}\n"
        "exit 0\n",
    )
    _write_executable(
        mock_bin / "curl",
        "#!/usr/bin/env bash\n"
        "if [ -n \"${RS_ARGS_LOG:-}\" ]; then\n"
        "  for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s \"$RS_ARGS_LOG\" ] && break; sleep 0.05; done\n"
        "fi\n"
        "exit 0\n",
    )
    real_py = sys.executable
    _write_executable(
        mock_bin / "python3",
        f"#!{real_py}\n"
        "import json, os, sys\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == '-m' and sys.argv[2] == 'infer_rsi.bench.cc_stage_score':\n"
        "    with open(os.environ['SPY_OUT'], 'w', encoding='utf-8') as fh:\n"
        "        json.dump(sys.argv[3:], fh)\n"
        "    sys.exit(0)\n"
        f"os.execv({real_py!r}, [{real_py!r}] + sys.argv[1:])\n",
    )
    env = dict(os.environ)
    env["PATH"] = f"{mock_bin}:{env.get('PATH', '')}"
    env["LAB_ROOT"] = str(REPO_ROOT)
    env["CONTAINER_CLI"] = str(mock_bin / "docker")
    env["SPY_OUT"] = str(spy_out)
    env["GPU_CHECK_RETRIES"] = "1"
    env["GPU_CHECK_SLEEP_S"] = "0"
    env["INFER_RSI_PROFILE_LOG"] = "0"
    for k in (
        "MODE", "PRESET", "DEVS", "GPU_IDS", "CUDA_VISIBLE_DEVICES",
        "MM_WARMUP_PER_PREFILL", "MM_PAYLOAD_ORDER", "AUTO_REBIND", "SWING_COUNT", "BENCH_MODE",
        "AUTO_SJF_PRIORITY", "DISABLE_MTP", "SPECULATIVE_TOKENS",
    ):
        env.pop(k, None)
    return env, docker_log, spy_out, rs_bin


class TestH800CcLadderRunner(unittest.TestCase):
    def test_bash_syntax_executable_and_registry_entry(self) -> None:
        self.assertTrue(RUNNER.is_file())
        self.assertTrue(os.access(RUNNER, os.X_OK), "h800_cc_ladder.sh must be executable")
        src = RUNNER.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: Apache-2.0", src)
        self.assertIn("ops verify-spec", src)
        self.assertIn("VLLM_SSM_CONV_STATE_LAYOUT=DS", src)
        self.assertIn("NixlConnector", src)
        self.assertIn("ccbench-h800-${RUN_ID}", src)
        res = subprocess.run(["bash", "-n", str(RUNNER)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"bash -n failed: {res.stderr}")

        self.assertEqual(audit_unregistered_scripts(REPO_ROOT), [])
        meta = verify_registered_script("h800_cc_ladder", repo_root=REPO_ROOT)
        self.assertEqual(meta["status"], "active")
        self.assertEqual(meta["path"], "infer_rsi/bench/runners/h800_cc_ladder.sh")
        reg = load_script_registry()["scripts"]["h800_cc_ladder"]
        for field in ("spec_json", "run_id", "mode", "preset", "devs", "gpu_ids", "mm_warmup_per_prefill", "bench_mode"):
            self.assertIn(field, reg["args_schema"])

    def test_verify_spec_passes_and_blocks_retired_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "good.json"
            bad = root / "bad.json"
            good.write_text(json.dumps({"run_id": "h800_ok", "mode": "dp8"}), encoding="utf-8")
            bad.write_text(
                json.dumps({"run_id": "h800_bad", "env_vars": {"VLLM_ASCEND_FUSED_SHARED_GATE": "1"}}),
                encoding="utf-8",
            )
            self.assertTrue(verify_run_spec(good, script_id="h800_cc_ladder", repo_root=REPO_ROOT)["ok"])
            rep_bad = verify_run_spec(bad, script_id="h800_cc_ladder", repo_root=REPO_ROOT)
            self.assertFalse(rep_bad["ok"])
            self.assertEqual(rep_bad["verdict"], "RETIRED_FLAG_BLOCKED")

            env, docker_log, _, _ = _make_mock_env(root)
            res = subprocess.run(["bash", str(RUNNER), str(bad)], env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("RETIRED_FLAG_BLOCKED", res.stdout + res.stderr)
            self.assertFalse(docker_log.exists())

    def test_invalid_parameter_interception(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, docker_log, _, rs_bin = _make_mock_env(root)
            base = {
                "run_id": "h800_test",
                "mode": "pd_5p3d",
                "img": "vllm/vllm-openai:latest",
                "model_dir": str(root / "model"),
                "cache_dir": str(root / "cache"),
                "out_dir": str(root / "out"),
                "archive_dir": str(root / "archive"),
                "rs_bin": str(rs_bin),
            }
            cases = [
                ({**base, "preset": "bogus_preset"}, "unknown PRESET"),
                ({**base, "mode": "invalid_topo"}, "unsupported MODE"),
                ({**base, "devs": "0,1,2,3"}, "requires 8 GPUs"),
                ({**base, "devs": "0,0,1,2,3,4,5,6"}, "duplicate GPU IDs"),
                ({**base, "mm_warmup_per_prefill": -1}, "MM_WARMUP_PER_PREFILL"),
                ({**base, "run_id": "../bad id"}, "RUN_ID"),
                ({**base, "rs_bin": ""}, "RS_BIN"),
                ({**base, "bench_mode": "unknown_bench"}, "unsupported BENCH_MODE"),
                ({**base, "mm_payload_order": "bogus_order"}, "unsupported MM_PAYLOAD_ORDER"),
            ]
            for idx, (spec_obj, needle) in enumerate(cases):
                sp = root / f"bad_{idx}.json"
                sp.write_text(json.dumps(spec_obj), encoding="utf-8")
                res = subprocess.run(["bash", str(RUNNER), str(sp)], env=env, capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 2, f"case {idx} expected exit 2, got {res.returncode}: {res.stderr}")
                self.assertIn(needle, res.stderr, f"case {idx} stderr missing {needle!r}: {res.stderr}")
            self.assertFalse(docker_log.exists(), "invalid specs must fail before touching docker")

    def test_polite_nvidia_smi_busy_gpu_aborts_without_starting_container(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            busy_line = "GPU-00000000-0000-0000-0000-000000000002, 99999, python3"
            env, docker_log, _, rs_bin = _make_mock_env(root, busy_gpu_line=busy_line)
            sp = root / "spec_busy.json"
            sp.write_text(
                json.dumps({
                    "run_id": "h800_busy_check",
                    "preset": "h800_5p3d_champion",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(root / "out"),
                    "archive_dir": str(root / "archive"),
                    "rs_bin": str(rs_bin),
                }),
                encoding="utf-8",
            )
            res = subprocess.run(["bash", str(RUNNER), str(sp)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 1)
            self.assertIn("gpu2:pid=99999", res.stderr)
            self.assertIn("never kills foreign processes", res.stderr)
            self.assertFalse(docker_log.exists())

    def test_e2e_presets_topologies_mm_warmup_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, docker_log, spy_out, rs_bin = _make_mock_env(root)

            # 1) PRESET=h800_5p3d_champion (default MM_WARMUP_PER_PREFILL=2 -> 5 direct P URLs)
            out1 = root / "out_5p3d"
            sp1 = root / "spec_5p3d.json"
            sp1.write_text(
                json.dumps({
                    "run_id": "h800_s4_champ",
                    "preset": "h800_5p3d_champion",
                    "base_port": 22500,
                    "port": 22998,
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(out1),
                    "archive_dir": str(root / "archive"),
                    "rs_bin": str(rs_bin),
                }),
                encoding="utf-8",
            )
            res1 = subprocess.run(["bash", str(RUNNER), str(sp1)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res1.returncode, 0, f"5p3d failed: {res1.stdout}\n{res1.stderr}")
            eff1 = (out1 / "h800_s4_champ_effective_env.txt").read_text(encoding="utf-8")
            for tok in ("preset=h800_5p3d_champion", "kv_role=kv_both", "ucg=1", "dis_mtp=1", "sjf=1", "mm_warm=2"):
                self.assertIn(tok, eff1)
            args1 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(args1[args1.index("--mm-warmup-per-prefill") + 1], "2")
            self.assertEqual(args1[args1.index("--power-source") + 1], "gpu")
            self.assertEqual(args1[args1.index("--gpu-indices") + 1], "0,1,2,3,4,5,6,7")
            targets1 = [args1[i + 1] for i, a in enumerate(args1) if a == "--mm-warmup-target-url"]
            self.assertEqual(targets1, [f"http://127.0.0.1:{22500 + i}" for i in range(5)])
            dlog = docker_log.read_text(encoding="utf-8")
            self.assertIn('--name ccbench-h800-h800_s4_champ --gpus "device=0,1,2,3,4,5,6,7"', dlog)
            self.assertIn("CLEANED_ccbench-h800-h800_s4_champ_OK", res1.stdout)

            # 2) PRESET=h800_dp8_champion with explicit mm_warmup_per_prefill=0 (legacy parity)
            out2 = root / "out_dp8"
            sp2 = root / "spec_dp8.json"
            sp2.write_text(
                json.dumps({
                    "run_id": "h800_dp8_legacy",
                    "preset": "h800_dp8_champion",
                    "mm_warmup_per_prefill": 0,
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(out2),
                    "archive_dir": str(root / "archive"),
                }),
                encoding="utf-8",
            )
            res2 = subprocess.run(["bash", str(RUNNER), str(sp2)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res2.returncode, 0, f"dp8 failed: {res2.stdout}\n{res2.stderr}")
            self.assertIn("mm_warm=0", (out2 / "h800_dp8_legacy_effective_env.txt").read_text(encoding="utf-8"))
            args2 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(args2[args2.index("--mm-warmup-per-prefill") + 1], "0")
            self.assertEqual(args2[args2.index("--mm-warmup-num-prefills") + 1], "8")
            self.assertNotIn("--mm-warmup-target-url", args2)

            # 3) standalone_1die on GPU 3 + auto_rebind=1 on 5P+3D (6 warmup targets: p0..p4 + swing b2)
            out3 = root / "out_s1"
            sp3 = root / "spec_s1.json"
            sp3.write_text(
                json.dumps({
                    "run_id": "h800_s1_gpu3",
                    "mode": "standalone_1die",
                    "devs": "3",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(out3),
                    "archive_dir": str(root / "archive"),
                }),
                encoding="utf-8",
            )
            res3 = subprocess.run(["bash", str(RUNNER), str(sp3)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res3.returncode, 0, f"standalone_1die failed: {res3.stdout}\n{res3.stderr}")
            args3 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(args3[args3.index("--mm-warmup-per-prefill") + 1], "2")
            self.assertEqual(args3[args3.index("--mm-warmup-num-prefills") + 1], "1")
            self.assertEqual(args3[args3.index("--gpu-indices") + 1], "3")
            self.assertEqual(args3[args3.index("--num-dies") + 1], "1")

            out4 = root / "out_rebind"
            sp4 = root / "spec_rebind.json"
            sp4.write_text(
                json.dumps({
                    "run_id": "h800_rebind",
                    "preset": "h800_5p3d_champion",
                    "auto_rebind": True,
                    "swing_count": 3,
                    "base_port": 22500,
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(out4),
                    "archive_dir": str(root / "archive"),
                    "rs_bin": str(rs_bin),
                }),
                encoding="utf-8",
            )
            res4 = subprocess.run(["bash", str(RUNNER), str(sp4)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res4.returncode, 0, f"rebind failed: {res4.stdout}\n{res4.stderr}")
            args4 = json.loads(spy_out.read_text(encoding="utf-8"))
            targets4 = [args4[i + 1] for i, a in enumerate(args4) if a == "--mm-warmup-target-url"]
            self.assertEqual(targets4, [f"http://127.0.0.1:{22500 + i}" for i in range(6)])

    def test_mme_bench_mode_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, _, _, _ = _make_mock_env(root)
            mme_spy = root / "mme_args.json"
            mme_script = root / "fake_mme.py"
            mme_script.write_text(
                f"import json, sys; open({str(mme_spy)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            env["MME_EVAL_SCRIPT"] = str(mme_script)
            env["MME_DATASET_DIR"] = str(root / "mme_data")
            sp = root / "spec_mme.json"
            sp.write_text(
                json.dumps({
                    "run_id": "h800_mme_gate",
                    "mode": "standalone_1die",
                    "devs": "0",
                    "port": 22999,
                    "bench_mode": "mme",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(root / "out_mme"),
                    "archive_dir": str(root / "archive"),
                }),
                encoding="utf-8",
            )
            res = subprocess.run(["bash", str(RUNNER), str(sp)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"mme mode failed: {res.stdout}\n{res.stderr}")
            mme_args = json.loads(mme_spy.read_text(encoding="utf-8"))
            self.assertEqual(mme_args[mme_args.index("--enable-thinking") + 1], "false")
            self.assertEqual(mme_args[mme_args.index("--base-url") + 1], "http://127.0.0.1:22999")

    def test_auto_derived_requests_warmup_and_champion_slack4_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env, _, spy_out, rs_bin = _make_mock_env(root)
            rs_log = root / "rs_args.log"
            env["RS_ARGS_LOG"] = str(rs_log)

            # 1) 8-GPU h800_5p3d_champion (default cpd=8 -> c=64): requests=128, warmup=32, slack=4
            sp1 = root / "spec_champ_defaults.json"
            sp1.write_text(
                json.dumps({
                    "run_id": "h800_c64_defaults",
                    "preset": "h800_5p3d_champion",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(root / "out1"),
                    "archive_dir": str(root / "archive"),
                    "rs_bin": str(rs_bin),
                }),
                encoding="utf-8",
            )
            r1 = subprocess.run(["bash", str(RUNNER), str(sp1)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            a1 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(a1[a1.index("--requests") + 1], "128")
            self.assertEqual(a1[a1.index("--warmup") + 1], "32")
            self.assertEqual(a1[a1.index("--mm-payload-order") + 1], "image-first")
            self.assertIn("mm_order=image-first", (root / "out1" / "h800_c64_defaults_effective_env.txt").read_text(encoding="utf-8"))
            self.assertIn("--prefill-affinity-max-slack 4", rs_log.read_text(encoding="utf-8"))

            # 2) standalone_1die (default cpd=8 -> c=8): floors at requests=64, warmup=16
            sp2 = root / "spec_s1_defaults.json"
            sp2.write_text(
                json.dumps({
                    "run_id": "h800_s1_defaults",
                    "mode": "standalone_1die",
                    "devs": "0",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(root / "out2"),
                    "archive_dir": str(root / "archive"),
                }),
                encoding="utf-8",
            )
            r2 = subprocess.run(["bash", str(RUNNER), str(sp2)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            a2 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(a2[a2.index("--requests") + 1], "64")
            self.assertEqual(a2[a2.index("--warmup") + 1], "16")
            self.assertEqual(a2[a2.index("--mm-payload-order") + 1], "text-first")

            # 3) Explicit overrides (ccv2_requests, ccv2_warmup, prefill_affinity_max_slack, mm_payload_order) preserved
            sp3 = root / "spec_override.json"
            sp3.write_text(
                json.dumps({
                    "run_id": "h800_override",
                    "preset": "h800_5p3d_champion",
                    "ccv2_requests": 96,
                    "ccv2_warmup": 20,
                    "prefill_affinity_max_slack": 2,
                    "mm_payload_order": "text-first",
                    "img": "vllm/vllm-openai:latest",
                    "model_dir": str(root / "model"),
                    "cache_dir": str(root / "cache"),
                    "out_dir": str(root / "out3"),
                    "archive_dir": str(root / "archive"),
                    "rs_bin": str(rs_bin),
                }),
                encoding="utf-8",
            )
            r3 = subprocess.run(["bash", str(RUNNER), str(sp3)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(r3.returncode, 0, r3.stderr)
            a3 = json.loads(spy_out.read_text(encoding="utf-8"))
            self.assertEqual(a3[a3.index("--requests") + 1], "96")
            self.assertEqual(a3[a3.index("--warmup") + 1], "20")
            self.assertEqual(a3[a3.index("--mm-payload-order") + 1], "text-first")
            self.assertIn("--prefill-affinity-max-slack 2", rs_log.read_text(encoding="utf-8"))

    def test_cc_stage_score_stream_payload_order_semantics(self) -> None:
        from unittest.mock import patch
        from infer_rsi.bench import cc_stage_score as css
        from infer_rsi.bench import commercial_composite as cc

        captured: list[dict] = []

        class _FakeResp:
            status = 200
            def read(self):
                return b""
            def __iter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":1}}\n',
                    b"data: [DONE]\n",
                ])

        class _FakeConn:
            def request(self, method, path, body=b"", headers=None):
                captured.append(json.loads(body.decode("utf-8")))
            def getresponse(self):
                return _FakeResp()
            def close(self):
                return None

        req = cc.CompositeRequest(
            req_id=0, slice_id="adv_multimodal", prompt="Describe frame",
            max_tokens=16, shared_prefix_key="k", has_vision_frame=True, vision_frame_idx=0,
        )
        with patch("infer_rsi.bench.http_client._acquire_conn", return_value=(("http", "127.0.0.1", 9, 180), _FakeConn())):
            css.stream_openai_chat("http://127.0.0.1:9", "m", req)
            css.stream_openai_chat("http://127.0.0.1:9", "m", req, mm_payload_order="image-first")
        self.assertEqual([p["type"] for p in captured[0]["messages"][0]["content"]], ["text", "image_url"])
        self.assertEqual([p["type"] for p in captured[1]["messages"][0]["content"]], ["image_url", "text"])
        with self.assertRaises(ValueError):
            css.stream_openai_chat("http://127.0.0.1:9", "m", req, mm_payload_order="invalid")


if __name__ == "__main__":
    unittest.main()
