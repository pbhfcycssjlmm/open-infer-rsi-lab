# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green unit tests for Track G-LC Phase 2 (Persistent vs Ephemeral Pool Audit & CLI)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.graph_lifecycle import (
    TWO_MIB,
    AscendGraphLifecycleRegistry,
    BatchDescriptorSpec,
    CaptureBlueprint,
    GraphKind,
    PersistentAddressPin,
    PoolSpan,
    ReleaseReason,
    SpecializedPlan,
    VllmAscendRuntimeAdapter,
    WorkspaceLease,
    audit_persistent_pool_invariants,
    audit_worker_log_for_recapture_invariants,
)


class TestGraphLifecyclePhase2(unittest.TestCase):
    def test_persistent_pool_audit_detects_relocation_overlap_and_recompile(self) -> None:
        kv_before = PersistentAddressPin(name="kv_slab_0", base_ptr=16 * TWO_MIB, storage_offset_bytes=0)
        kv_same = PersistentAddressPin(name="kv_slab_0", base_ptr=16 * TWO_MIB, storage_offset_bytes=0)
        eph_clean = PoolSpan(name="act_ws", base_ptr=64 * TWO_MIB, size_bytes=8 * TWO_MIB)

        ok_rep = audit_persistent_pool_invariants(
            [kv_same],
            before_pins=[kv_before],
            pin_sizes_bytes={"kv_slab_0": 32 * TWO_MIB},
            ephemeral_spans=[eph_clean],
            post_freeze_compiles=0,
        )
        self.assertTrue(ok_rep.ok)
        self.assertEqual(ok_rep.verdict, "GLC_POOL_AUDIT_OK")

        # Trigger all 3 failure modes: relocation + address overlap + post-freeze recompile.
        kv_moved = PersistentAddressPin(name="kv_slab_0", base_ptr=20 * TWO_MIB, storage_offset_bytes=0)
        eph_overlap = PoolSpan(name="act_ws", base_ptr=24 * TWO_MIB, size_bytes=4 * TWO_MIB)
        bad_rep = audit_persistent_pool_invariants(
            [kv_moved],
            before_pins=[kv_before],
            pin_sizes_bytes={"kv_slab_0": 32 * TWO_MIB},
            ephemeral_spans=[eph_overlap],
            post_freeze_compiles=2,
        )
        self.assertFalse(bad_rep.ok)
        self.assertEqual(bad_rep.verdict, "GLC_POOL_AUDIT_FAILED")
        joined = "\n".join(bad_rep.errors)
        self.assertIn("PIN_RELOCATED", joined)
        self.assertIn("POOL_ADDRESS_OVERLAP", joined)
        self.assertIn("POST_FREEZE_RECOMPILE", joined)

    def test_runtime_adapter_preserves_blueprint_and_releases_workspace_leases(self) -> None:
        reg = AscendGraphLifecycleRegistry()
        ws = WorkspaceLease("shared_decode_ws", size_bytes=16 * TWO_MIB)
        reg.register_workspace(ws)

        descs = (BatchDescriptorSpec(1, 1), BatchDescriptorSpec(1, 2), BatchDescriptorSpec(4, 8))
        bp_target = CaptureBlueprint("target_full", GraphKind.TARGET_FULL, role="decode", descriptors=descs)
        bp_mtp = CaptureBlueprint("draft_mtp", GraphKind.DRAFT_MTP, role="decode", descriptors=descs)
        kv_pin = PersistentAddressPin("kv_main", base_ptr=32 * TWO_MIB, storage_offset_bytes=0)

        def _cap(_gen: int, bp: CaptureBlueprint) -> SpecializedPlan:
            active = () if bp.role == "prefill" else bp.descriptors
            return SpecializedPlan(blueprint=bp, active_descriptors=active, pruned_count=len(bp.descriptors) - len(active))

        target = VllmAscendRuntimeAdapter(
            participant_id="target_full",
            kind=GraphKind.TARGET_FULL,
            blueprint=bp_target,
            capture_fn=_cap,
            release_fn=lambda _r: 3,
            pins_fn=lambda: (kv_pin,),
            workspace_leases=(ws,),
        )
        mtp = VllmAscendRuntimeAdapter(
            participant_id="draft_mtp",
            kind=GraphKind.DRAFT_MTP,
            blueprint=bp_mtp,
            capture_fn=_cap,
            release_fn=lambda _r: 3,
            pins_fn=lambda: (kv_pin,),
            workspace_leases=(ws,),
        )
        reg.register(target)
        reg.register(mtp)

        r1 = reg.capture_all()
        self.assertEqual(r1.captured_graphs, 6)
        self.assertEqual(ws.holders, {"target_full", "draft_mtp"})
        self.assertFalse(reg.try_gc_workspace("shared_decode_ws"))

        # Hot-switch decode -> prefill -> decode: blueprint survives intact.
        reg.recapture_all(
            ReleaseReason.PD_ROLE_SWITCH,
            blueprint_overrides={"draft_mtp": bp_mtp.with_role_and_descriptors(role="prefill")},
        )
        self.assertEqual(mtp.active_graph_count(), 0)
        self.assertEqual(target.active_graph_count(), 3)

        reg.recapture_all(
            ReleaseReason.PD_ROLE_SWITCH,
            blueprint_overrides={"draft_mtp": bp_mtp.with_role_and_descriptors(role="decode")},
        )
        self.assertEqual(mtp.active_graph_count(), 3)
        reg.release_all(ReleaseReason.SLEEP_WAKE)
        self.assertTrue(reg.try_gc_workspace("shared_decode_ws"))

    def test_worker_log_and_cli_graph_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            good_log = tmp_dir / "worker_good.log"
            good_log.write_text(
                "[INFO] Compiling static kernel for bucket 1\n"
                "[INFO] DLPack rebase KV cache storage_offset=0 alignment=2MiB\n"
                "[INFO] npugraph_ex: 2 graph(s) disarmed, post_freeze_compiles=0\n",
                encoding="utf-8",
            )
            rep = audit_worker_log_for_recapture_invariants(good_log.read_text(encoding="utf-8"))
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["kv_zero_offset_witness"])
            self.assertEqual(rep["post_freeze_compiles"], 0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ok = cli_main(["ops", "graph-audit", "--log", str(good_log), "--json"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "GLC_LOG_AUDIT_OK")

            bad_log = tmp_dir / "worker_bad.log"
            bad_log.write_text(
                "[INFO] npugraph_ex: 2 graph(s) disarmed, post_freeze_compiles=0\n"
                "[INFO] Compiling static kernel for live bucket 16\n"
                "[ERROR] ACL_ERROR_RT_MEMORY_ADDRESS_UNALIGNED on replay\n",
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_bad = cli_main(["ops", "graph-audit", "--log", str(bad_log), "--json"])
            self.assertEqual(rc_bad, 2)
            out_bad = json.loads(buf2.getvalue())
            self.assertFalse(out_bad["ok"])
            self.assertEqual(out_bad["post_freeze_compiles"], 1)

            snap = tmp_dir / "pins.json"
            snap.write_text(
                json.dumps(
                    {
                        "before_pins": [{"name": "kv0", "base_ptr": 8 * TWO_MIB, "storage_offset_bytes": 0}],
                        "after_pins": [{"name": "kv0", "base_ptr": 8 * TWO_MIB, "storage_offset_bytes": 0}],
                        "ephemeral_spans": [{"name": "ws0", "base_ptr": 32 * TWO_MIB, "size_bytes": TWO_MIB}],
                        "post_freeze_compiles": 0,
                    }
                ),
                encoding="utf-8",
            )
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc_snap = cli_main(["ops", "graph-audit", "--snapshot", str(snap), "--json"])
            self.assertEqual(rc_snap, 0)
            self.assertEqual(json.loads(buf3.getvalue())["verdict"], "GLC_POOL_AUDIT_OK")


if __name__ == "__main__":
    unittest.main()
