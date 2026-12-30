# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Ascend Graph & Memory-Pool Lifecycle Contract (Track G-LC Phase 1).

Provides a single, immutable-blueprint, fail-before-release protocol spanning
Target FULL, Target Piecewise/Inner, Draft (AR/MTP/DFlash/DSpark), Encoder,
and KV/Workspace pools — eliminating fragmented per-manager lifecycle rot
(#26135, #27324, #27248, #27261, vllm#67602 / #67629).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class GraphKind(str, Enum):
    """Canonical graph & memory-pool participant categories."""

    KV_POOL = "kv_pool"
    TARGET_FULL = "target_full"
    TARGET_PIECEWISE_INNER = "target_piecewise_inner"
    ENCODER = "encoder"
    DRAFT_AR = "draft_ar"
    DRAFT_MTP = "draft_mtp"
    DRAFT_DFLASH = "draft_dflash"
    DRAFT_DSPARK = "draft_dspark"


# Capture proceeds base-up (KV -> Target -> Inner -> Encoder -> Drafts);
# release runs in strict reverse order so dependents drop before providers.
CAPTURE_ORDER: dict[GraphKind, int] = {
    GraphKind.KV_POOL: 10,
    GraphKind.TARGET_FULL: 20,
    GraphKind.TARGET_PIECEWISE_INNER: 30,
    GraphKind.ENCODER: 40,
    GraphKind.DRAFT_AR: 50,
    GraphKind.DRAFT_MTP: 51,
    GraphKind.DRAFT_DFLASH: 52,
    GraphKind.DRAFT_DSPARK: 53,
}


class LifecycleState(str, Enum):
    UNINITIALIZED = "uninitialized"
    CAPTURED = "captured"
    RELEASED = "released"


class ReleaseReason(str, Enum):
    SLEEP_WAKE = "sleep_wake"
    WEIGHT_RELOAD = "weight_reload"
    ELASTIC_EP = "elastic_ep"
    PD_ROLE_SWITCH = "pd_role_switch"
    BUCKET_RESHAPE = "bucket_reshape"
    RUNTIME_KERNEL_SWAP = "runtime_kernel_swap"


@dataclass(frozen=True)
class BatchDescriptorSpec:
    """Immutable hashable descriptor in a capture blueprint."""

    batch_size: int
    num_tokens: int
    mode: str = "FULL"
    extra: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CaptureBlueprint:
    """Immutable base capture plan — NEVER mutated by runtime specialization.

    Separating CaptureBlueprint from SpecializedPlan permanently eliminates
    second-pass pruning/recapture corruption (#27324, #26135).
    """

    participant_id: str
    kind: GraphKind
    role: str = "hybrid"  # hybrid | prefill | decode
    descriptors: tuple[BatchDescriptorSpec, ...] = ()
    dynamic_k_steps: tuple[int, ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()

    def with_role_and_descriptors(
        self,
        *,
        role: str | None = None,
        descriptors: tuple[BatchDescriptorSpec, ...] | None = None,
        dynamic_k_steps: tuple[int, ...] | None = None,
    ) -> "CaptureBlueprint":
        return CaptureBlueprint(
            participant_id=self.participant_id,
            kind=self.kind,
            role=self.role if role is None else role,
            descriptors=self.descriptors if descriptors is None else descriptors,
            dynamic_k_steps=self.dynamic_k_steps if dynamic_k_steps is None else dynamic_k_steps,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class SpecializedPlan:
    """Ephemeral capture plan derived fresh from CaptureBlueprint each pass."""

    blueprint: CaptureBlueprint
    active_descriptors: tuple[BatchDescriptorSpec, ...]
    pruned_count: int = 0


@dataclass(frozen=True)
class PersistentAddressPin:
    """Persistent device allocation contract surviving graph release/recapture.

    Enforces 2 MiB zero-offset KV alignment (#27261) and frozen CANN static
    kernel compilation (#27248) across recapture boundaries.
    """

    name: str
    base_ptr: int
    storage_offset_bytes: int = 0
    alignment_bytes: int = 2 * 1024 * 1024
    static_kernel_frozen: bool = True

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.storage_offset_bytes != 0:
            errs.append(f"{self.name}: non-zero storage_offset_bytes={self.storage_offset_bytes} breaks static-kernel reuse")
        if self.alignment_bytes > 0 and (self.base_ptr % self.alignment_bytes) != 0:
            errs.append(f"{self.name}: base_ptr={hex(self.base_ptr)} not aligned to {self.alignment_bytes} bytes")
        if not self.static_kernel_frozen:
            errs.append(f"{self.name}: static_kernel_frozen=False risks live recapture recompilation stalls")
        return errs


@dataclass
class WorkspaceLease:
    """Ref-counted ephemeral workspace preventing GC use-after-free (vllm#67629)."""

    workspace_id: str
    size_bytes: int
    holders: set[str] = field(default_factory=set)
    freed: bool = False

    def acquire(self, holder_id: str) -> None:
        if self.freed:
            raise RuntimeError(f"WORKSPACE_USE_AFTER_FREE: {self.workspace_id} already freed before {holder_id} acquired it")
        self.holders.add(holder_id)

    def release(self, holder_id: str) -> None:
        self.holders.discard(holder_id)

    def try_free(self) -> bool:
        """Free workspace only when zero active graphs hold a lease."""
        if self.holders:
            return False
        self.freed = True
        return True


@runtime_checkable
class GraphParticipant(Protocol):
    """Unified interface implemented by every graph/pool-owning subsystem."""

    participant_id: str
    kind: GraphKind
    state: LifecycleState

    def immutable_blueprint(self) -> CaptureBlueprint: ...

    def validate_transition(
        self,
        reason: ReleaseReason,
        new_blueprint: CaptureBlueprint | None = None,
    ) -> list[str]: ...

    def release_graphs(self, reason: ReleaseReason) -> int: ...

    def capture_graphs(
        self,
        pool_generation: int,
        blueprint: CaptureBlueprint,
    ) -> SpecializedPlan: ...

    def active_graph_count(self) -> int: ...

    def persistent_pins(self) -> tuple[PersistentAddressPin, ...]: ...
