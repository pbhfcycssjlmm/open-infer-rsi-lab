# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green unit tests for Stage E `mallm ops nextgen-probe` substrate auditor."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.ops import probe_nextgen_substrate


class TestNextGenSubstrateProbe(unittest.TestCase):
    def test_ready_for_ab_when_fa3_triton_and_inductor_passes_exist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "vllm_ascend/attention/flash_attention_v3.py",
                "vllm_ascend/attention/fa_v1.py",
                "vllm_ascend/compilation/graph_fusion_pass_manager.py",
                "vllm_ascend/compilation/passes/norm_quant_fusion_pass.py",
                "vllm_ascend/worker/worker.py",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# stub\n", encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([
                    "ops", "nextgen-probe",
                    "--vllm-ascend-root", str(root),
                    "--packages", "flash-attn-npu-3,triton-ascend,torch-npu",
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["verdict"], "NEXTGEN_READY_FOR_AB")
            self.assertTrue(rep["fa3_ready"])
            self.assertTrue(rep["fa_v1_ready"])
            self.assertTrue(rep["triton_ready"])
            self.assertTrue(rep["inductor_passes_ready"])
            self.assertEqual(rep["readiness_score"], rep["max_score"])

    def test_legacy_substrate_flags_retiring_env_and_advises_keeping_local_pack(self) -> None:
        rep = probe_nextgen_substrate(
            vllm_ascend_root=None,
            installed_packages=["torch"],
            active_env={"VLLM_ASCEND_ENABLE_NPUGRAPH_EX": "1", "VLLM_ASCEND_ENABLE_STATIC_KERNEL": "true"},
        )
        self.assertEqual(rep.verdict, "LEGACY_SUBSTRATE_LOCAL_ONLY")
        self.assertFalse(rep.fa3_ready)
        self.assertEqual(len(rep.retiring_flags_detected), 2)
        self.assertTrue(any("flash_attn_npu_3" in a for a in rep.recommended_actions))


if __name__ == "__main__":
    unittest.main()
