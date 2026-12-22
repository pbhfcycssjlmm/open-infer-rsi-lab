# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for Track G-LC Phase 1: Unified Ascend Graph Lifecycle Registry."""

from __future__ import annotations

import unittest

from ascend_vllm.devtools.graph_lifecycle import (
    AscendGraphLifecycleRegistry,
    BatchDescriptorSpec,
    CaptureBlueprint,
    GraphKind,
    GraphLifecycleError,
    LifecycleState,
    PersistentAddressPin,
    ReleaseReason,
    SpecializedPlan,
    WorkspaceLease,
)


class _SimulatedParticipant:
    """Deterministic zero-NPU participant covering Target/Inner/Draft/Encoder/KV."""

    def __init__(
        self,
        participant_id: str,
        kind: GraphKind,
        descs: tuple[BatchDescriptorSpec, ...],
        *,
        role: str = "hybrid",
        dynamic_k_steps: tuple[int, ...] = (),
        pins: tuple[PersistentAddressPin, ...] = (),
        workspace: WorkspaceLease | None = None,
        reject_reasons: set[ReleaseReason] | None = None,
    ) -> None:
        self.participant_id = participant_id
        self.kind = kind
        self.state = LifecycleState.UNINITIALIZED
        self._blueprint = CaptureBlueprint(
            participant_id=participant_id,
            kind=kind,
            role=role,
            descriptors=descs,
            dynamic_k_steps=dynamic_k_steps,
        )
        self._pins = pins
        self._workspace = workspace
        self._reject_reasons = reject_reasons or set()
        self._live_graphs: dict[BatchDescriptorSpec, int] = {}

    def immutable_blueprint(self) -> CaptureBlueprint:
        return self._blueprint

    def validate_transition(
        self,
        reason: ReleaseReason,
        new_blueprint: CaptureBlueprint | None = None,
    ) -> list[str]:
        if reason in self._reject_reasons:
            return [f"unsupported transition for {reason.value}"]
        return []

    def release_graphs(self, reason: ReleaseReason) -> int:
        count = len(self._live_graphs)
        self._live_graphs.clear()
        if self._workspace is not None:
            self._workspace.release(self.participant_id)
        self.state = LifecycleState.RELEASED
        return count

    def capture_graphs(self, pool_generation: int, blueprint: CaptureBlueprint) -> SpecializedPlan:
        # Derive specialized plan fresh from immutable blueprint (never overwrite blueprint!)
        self._blueprint = blueprint
        if self._workspace is not None:
            self._workspace.acquire(self.participant_id)
        kept = tuple(
            d
            for d in blueprint.descriptors
            if not blueprint.dynamic_k_steps or d.num_tokens <= max(blueprint.dynamic_k_steps) * d.batch_size
        )
        self._live_graphs = {d: pool_generation for d in kept}
        self.state = LifecycleState.CAPTURED
        return SpecializedPlan(
            blueprint=blueprint,
            active_descriptors=kept,
            pruned_count=len(blueprint.descriptors) - len(kept),
        )

    def active_graph_count(self) -> int:
        return len(self._live_graphs)

    def persistent_pins(self) -> tuple[PersistentAddressPin, ...]:
        return self._pins


def _full_stack_registry() -> tuple[AscendGraphLifecycleRegistry, WorkspaceLease]:
    reg = AscendGraphLifecycleRegistry()
    ws = WorkspaceLease(workspace_id="hccl_allreduce_fusion_ws", size_bytes=64 * 1024 * 1024)
    reg.register_workspace(ws)
    kv_pin = PersistentAddressPin(name="kv_cache_2mb", base_ptr=0x10000000, storage_offset_bytes=0, static_kernel_frozen=True)

    d_full = (BatchDescriptorSpec(1, 1), BatchDescriptorSpec(4, 4), BatchDescriptorSpec(16, 16))
    d_inner = (BatchDescriptorSpec(1, 64, mode="PIECEWISE"), BatchDescriptorSpec(4, 256, mode="PIECEWISE"))
    d_draft = (BatchDescriptorSpec(1, 2), BatchDescriptorSpec(4, 8), BatchDescriptorSpec(8, 32))
    d_enc = (BatchDescriptorSpec(1, 576, mode="ENCODER"),)

    reg.register(_SimulatedParticipant("kv_main", GraphKind.KV_POOL, (), pins=(kv_pin,)))
    reg.register(_SimulatedParticipant("target_full", GraphKind.TARGET_FULL, d_full, workspace=ws))
    reg.register(_SimulatedParticipant("target_inner", GraphKind.TARGET_PIECEWISE_INNER, d_inner, workspace=ws))
    reg.register(_SimulatedParticipant("mm_encoder", GraphKind.ENCODER, d_enc))
    reg.register(_SimulatedParticipant("mtp_draft", GraphKind.DRAFT_MTP, d_draft, dynamic_k_steps=(1, 2)))
    return reg, ws


class TestGraphLifecycleRegistry(unittest.TestCase):
    def test_multi_graph_dependency_order_and_idempotent_3pass_recapture(self) -> None:
        """Covers Target FULL + Inner + Encoder + Draft MTP + KV Pool across 3 passes (#27324)."""
        reg, _ = _full_stack_registry()
        c1 = reg.capture_all()
        self.assertEqual(c1.participants, ["kv_main", "target_full", "target_inner", "mm_encoder", "mtp_draft"])
        # mtp_draft prunes (8, 32) > 2*8=16, keeping 2/3 descriptors -> total 3+2+1+2 = 8
        self.assertEqual(c1.captured_graphs, 8)

        # Pass 2 & Pass 3 must remain strictly idempotent (never drop 2 -> 0 like #27324!)
        for expected_gen in (2, 3):
            rec = reg.recapture_all(ReleaseReason.WEIGHT_RELOAD)
            self.assertEqual(rec.pool_generation, expected_gen)
            self.assertEqual(rec.released_graphs, 8)
            self.assertEqual(rec.captured_graphs, 8)
            self.assertEqual(rec.static_kernel_recompiles, 0)
            self.assertEqual(rec.details["release_order"], ["mtp_draft", "mm_encoder", "target_inner", "target_full", "kv_main"])
            self.assertEqual(rec.details["capture_order"], ["kv_main", "target_full", "target_inner", "mm_encoder", "mtp_draft"])

    def test_fail_before_release_preserves_all_live_graphs(self) -> None:
        """If ANY participant rejects transition, ZERO live graphs are dropped (#26135)."""
        reg, _ = _full_stack_registry()
        bad_draft = _SimulatedParticipant(
            "dflash_draft",
            GraphKind.DRAFT_DFLASH,
            (BatchDescriptorSpec(1, 4),),
            reject_reasons={ReleaseReason.ELASTIC_EP},
        )
        reg.register(bad_draft)
        reg.capture_all()
        before = reg.snapshot_status()

        with self.assertRaises(GraphLifecycleError):
            reg.recapture_all(ReleaseReason.ELASTIC_EP)

        # Every live graph across Target, Inner, Encoder, MTP, and DFlash survives intact!
        self.assertEqual(reg.snapshot_status(), before)

    def test_workspace_lease_blocks_gc_use_after_free(self) -> None:
        """Prevents old-pass GC from freeing a workspace leased by live graphs (vllm#67629)."""
        reg, ws = _full_stack_registry()
        reg.capture_all()
        self.assertFalse(reg.try_gc_workspace("hccl_allreduce_fusion_ws"))
        self.assertFalse(ws.freed)

        reg.release_all(ReleaseReason.SLEEP_WAKE)
        self.assertTrue(reg.try_gc_workspace("hccl_allreduce_fusion_ws"))
        self.assertTrue(ws.freed)

    def test_persistent_kv_offset_and_unfrozen_static_kernel_rejected_before_release(self) -> None:
        """Enforces 2 MiB zero-offset KV (#27261) and frozen static kernels (#27248)."""
        reg = AscendGraphLifecycleRegistry()
        bad_pin = PersistentAddressPin(name="kv_bad", base_ptr=0x10000100, storage_offset_bytes=4096, static_kernel_frozen=False)
        reg.register(_SimulatedParticipant("kv_main", GraphKind.KV_POOL, (), pins=(bad_pin,)))
        with self.assertRaises(GraphLifecycleError) as ctx:
            reg.capture_all()
        msg = str(ctx.exception)
        self.assertIn("non-zero storage_offset_bytes", msg)
        self.assertIn("not aligned", msg)
        self.assertIn("static_kernel_frozen=False", msg)

    def test_pd_role_hot_switch_prefill_to_decode_zero_recompile(self) -> None:
        """Cloud elasticity: switch a live worker role Prefill -> Decode without process reboot."""
        reg, _ = _full_stack_registry()
        reg.capture_all()
        decode_bp = CaptureBlueprint(
            participant_id="target_full",
            kind=GraphKind.TARGET_FULL,
            role="decode",
            descriptors=(BatchDescriptorSpec(1, 1), BatchDescriptorSpec(8, 8), BatchDescriptorSpec(32, 32), BatchDescriptorSpec(64, 64)),
        )
        rec = reg.recapture_all(
            ReleaseReason.PD_ROLE_SWITCH,
            blueprint_overrides={"target_full": decode_bp},
        )
        self.assertEqual(rec.static_kernel_recompiles, 0)
        snap = reg.snapshot_status()
        self.assertEqual(snap["participants"]["target_full"]["role"], "decode")
        self.assertEqual(snap["participants"]["target_full"]["active_graphs"], 4)


if __name__ == "__main__":
    unittest.main()
