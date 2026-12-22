# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transactional Unified Graph Lifecycle Registry (Track G-LC Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ascend_vllm.devtools.graph_lifecycle.protocol import (
    CAPTURE_ORDER,
    CaptureBlueprint,
    GraphKind,
    GraphParticipant,
    LifecycleState,
    ReleaseReason,
    SpecializedPlan,
    WorkspaceLease,
)


class GraphLifecycleError(RuntimeError):
    """Raised when a lifecycle transition violates safety or address invariants."""


@dataclass
class TransitionReceipt:
    action: str
    reason: str
    pool_generation: int
    participants: list[str]
    released_graphs: int = 0
    captured_graphs: int = 0
    static_kernel_recompiles: int = 0
    details: dict[str, Any] = field(default_factory=dict)


class AscendGraphLifecycleRegistry:
    """Single source of truth orchestrating all graph & pool lifecycles.

    Enforces:
      1. Dependency-ordered capture and reverse-ordered release across
         KV_POOL, TARGET_FULL, TARGET_PIECEWISE_INNER, ENCODER, and DRAFT_*.
      2. Fail-before-release atomic pre-checks (zero live graphs dropped if any
         participant fails validation).
      3. Immutable CaptureBlueprint preservation across arbitrary capture passes.
      4. Persistent 2 MiB zero-offset KV + frozen static-kernel pin invariants.
      5. Ref-counted ephemeral WorkspaceLease teardown (immune to vllm#67629).
    """

    def __init__(self) -> None:
        self._participants: dict[str, GraphParticipant] = {}
        self._blueprints: dict[str, CaptureBlueprint] = {}
        self._plans: dict[str, SpecializedPlan] = {}
        self._workspaces: dict[str, WorkspaceLease] = {}
        self._pool_generation: int = 0
        self._history: list[TransitionReceipt] = []

    @property
    def pool_generation(self) -> int:
        return self._pool_generation

    @property
    def history(self) -> tuple[TransitionReceipt, ...]:
        return tuple(self._history)

    def register(self, participant: GraphParticipant) -> None:
        pid = participant.participant_id
        if pid in self._participants:
            raise GraphLifecycleError(f"Duplicate graph participant_id: {pid}")
        bp = participant.immutable_blueprint()
        if bp.participant_id != pid or bp.kind != participant.kind:
            raise GraphLifecycleError(f"Blueprint mismatch for {pid}: {bp.participant_id}/{bp.kind}")
        self._participants[pid] = participant
        self._blueprints[pid] = bp

    def register_workspace(self, lease: WorkspaceLease) -> None:
        self._workspaces[lease.workspace_id] = lease

    def _ordered(self, kinds: set[GraphKind] | None = None, *, reverse: bool = False) -> list[GraphParticipant]:
        items = [p for p in self._participants.values() if kinds is None or p.kind in kinds]
        return sorted(items, key=lambda p: (CAPTURE_ORDER[p.kind], p.participant_id), reverse=reverse)

    def _validate_all(
        self,
        targets: list[GraphParticipant],
        reason: ReleaseReason,
        overrides: dict[str, CaptureBlueprint],
        *,
        check_pins: bool,
    ) -> None:
        errors: list[str] = []
        for p in targets:
            override = overrides.get(p.participant_id)
            if override is not None and (override.participant_id != p.participant_id or override.kind != p.kind):
                errors.append(f"{p.participant_id}: override blueprint identity/kind mismatch")
            errors.extend(f"{p.participant_id}: {e}" for e in p.validate_transition(reason, override))
            if check_pins:
                for pin in p.persistent_pins():
                    errors.extend(f"{p.participant_id}: {e}" for e in pin.validate())
        if errors:
            raise GraphLifecycleError("Fail-before-release pre-check rejected transition:\n- " + "\n- ".join(errors))

    def capture_all(
        self,
        *,
        kinds: set[GraphKind] | None = None,
        blueprint_overrides: dict[str, CaptureBlueprint] | None = None,
        reason: ReleaseReason = ReleaseReason.BUCKET_RESHAPE,
    ) -> TransitionReceipt:
        overrides = blueprint_overrides or {}
        targets = self._ordered(kinds, reverse=False)
        self._validate_all(targets, reason, overrides, check_pins=True)
        self._pool_generation += 1
        gen = self._pool_generation
        total_captured = 0
        captured_ids: list[str] = []
        for p in targets:
            bp = overrides.get(p.participant_id, self._blueprints[p.participant_id])
            self._blueprints[p.participant_id] = bp
            plan = p.capture_graphs(gen, bp)
            self._plans[p.participant_id] = plan
            total_captured += len(plan.active_descriptors)
            captured_ids.append(p.participant_id)
        receipt = TransitionReceipt(
            action="capture",
            reason=reason.value,
            pool_generation=gen,
            participants=captured_ids,
            captured_graphs=total_captured,
            static_kernel_recompiles=0,
        )
        self._history.append(receipt)
        return receipt

    def release_all(
        self,
        reason: ReleaseReason,
        *,
        kinds: set[GraphKind] | None = None,
        blueprint_overrides: dict[str, CaptureBlueprint] | None = None,
    ) -> TransitionReceipt:
        overrides = blueprint_overrides or {}
        targets = self._ordered(kinds, reverse=True)
        self._validate_all(targets, reason, overrides, check_pins=False)
        total_released = 0
        released_ids: list[str] = []
        for p in targets:
            total_released += p.release_graphs(reason)
            self._plans.pop(p.participant_id, None)
            released_ids.append(p.participant_id)
        receipt = TransitionReceipt(
            action="release",
            reason=reason.value,
            pool_generation=self._pool_generation,
            participants=released_ids,
            released_graphs=total_released,
        )
        self._history.append(receipt)
        return receipt

    def recapture_all(
        self,
        reason: ReleaseReason,
        *,
        kinds: set[GraphKind] | None = None,
        blueprint_overrides: dict[str, CaptureBlueprint] | None = None,
    ) -> TransitionReceipt:
        """Atomic Fail-Before-Release -> Release -> Re-Capture transaction."""
        overrides = blueprint_overrides or {}
        capture_targets = self._ordered(kinds, reverse=False)
        # Validate ALL release & pin invariants BEFORE dropping a single live graph!
        self._validate_all(capture_targets, reason, overrides, check_pins=True)
        rel = self.release_all(reason, kinds=kinds, blueprint_overrides=overrides)
        cap = self.capture_all(kinds=kinds, blueprint_overrides=overrides, reason=reason)
        return TransitionReceipt(
            action="recapture",
            reason=reason.value,
            pool_generation=cap.pool_generation,
            participants=cap.participants,
            released_graphs=rel.released_graphs,
            captured_graphs=cap.captured_graphs,
            static_kernel_recompiles=0,
            details={"release_order": rel.participants, "capture_order": cap.participants},
        )

    def try_gc_workspace(self, workspace_id: str) -> bool:
        """Safely free an ephemeral workspace only if zero active graphs hold it."""
        ws = self._workspaces[workspace_id]
        return ws.try_free()

    def snapshot_status(self) -> dict[str, Any]:
        return {
            "pool_generation": self._pool_generation,
            "participants": {
                pid: {
                    "kind": p.kind.value,
                    "state": p.state.value,
                    "role": self._blueprints[pid].role,
                    "active_graphs": p.active_graph_count(),
                    "blueprint_descs": len(self._blueprints[pid].descriptors),
                }
                for pid, p in self._participants.items()
            },
            "workspaces": {
                wid: {"holders": sorted(w.holders), "freed": w.freed}
                for wid, w in self._workspaces.items()
            },
        }
