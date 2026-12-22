# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Track G-LC Phase 2: Persistent vs Ephemeral Pool Adapters & Log Auditors.

Decouples persistent device pools (2 MiB zero-offset KV bases #27261, frozen
CANN static kernels #27248, pre-baked static-kernel artifacts) from ephemeral
graph activation / HCCL workspaces across recapture, sleep/wake, and P<->D
role hot-switch boundaries — with zero torch/torch_npu import at module load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Iterable

from ascend_vllm.devtools.graph_lifecycle.protocol import (
    CaptureBlueprint,
    GraphKind,
    LifecycleState,
    PersistentAddressPin,
    ReleaseReason,
    SpecializedPlan,
    WorkspaceLease,
)

TWO_MIB = 2 * 1024 * 1024


@dataclass(frozen=True)
class PoolSpan:
    """Device address span used to verify persistent vs ephemeral isolation."""

    name: str
    base_ptr: int
    size_bytes: int

    @property
    def end_ptr(self) -> int:
        return self.base_ptr + max(0, self.size_bytes)

    def overlaps(self, other: "PoolSpan") -> bool:
        if self.size_bytes <= 0 or other.size_bytes <= 0:
            return False
        return self.base_ptr < other.end_ptr and other.base_ptr < self.end_ptr


@dataclass
class PersistentPoolAuditReport:
    """Structured result for Phase 2 persistent-vs-ephemeral invariant audit."""

    ok: bool
    verdict: str
    checked_pins: int
    checked_ephemeral_spans: int
    post_freeze_compiles: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verdict": self.verdict,
            "checked_pins": self.checked_pins,
            "checked_ephemeral_spans": self.checked_ephemeral_spans,
            "post_freeze_compiles": self.post_freeze_compiles,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def audit_persistent_pool_invariants(
    after_pins: Iterable[PersistentAddressPin],
    *,
    before_pins: Iterable[PersistentAddressPin] | None = None,
    pin_sizes_bytes: dict[str, int] | None = None,
    ephemeral_spans: Iterable[PoolSpan] = (),
    post_freeze_compiles: int = 0,
    released_leases: Iterable[WorkspaceLease] = (),
) -> PersistentPoolAuditReport:
    """Verify persistent KV/static-kernel pins survived recapture cleanly."""
    after_list = list(after_pins)
    ephemeral_list = list(ephemeral_spans)
    sizes = pin_sizes_bytes or {}
    errors: list[str] = []
    warnings: list[str] = []

    after_map: dict[str, PersistentAddressPin] = {}
    for pin in after_list:
        if pin.name in after_map:
            errors.append(f"DUPLICATE_PIN: duplicate persistent pin {pin.name!r}")
        after_map[pin.name] = pin
        errors.extend(pin.validate())

    if before_pins is not None:
        before_map = {p.name: p for p in before_pins}
        for name, old_pin in before_map.items():
            new_pin = after_map.get(name)
            if new_pin is None:
                errors.append(f"PIN_DROPPED: persistent pin {name!r} disappeared across recapture")
                continue
            if new_pin.base_ptr != old_pin.base_ptr:
                errors.append(
                    f"PIN_RELOCATED: {name!r} moved {hex(old_pin.base_ptr)} -> {hex(new_pin.base_ptr)} "
                    "(invalidates pre-compiled static-kernel address cache)"
                )

    for pin in after_list:
        psize = sizes.get(pin.name, pin.alignment_bytes or TWO_MIB)
        pin_span = PoolSpan(pin.name, pin.base_ptr, psize)
        for eph in ephemeral_list:
            if pin_span.overlaps(eph):
                errors.append(
                    f"POOL_ADDRESS_OVERLAP: ephemeral workspace {eph.name!r} "
                    f"[{hex(eph.base_ptr)}, {hex(eph.end_ptr)}) overlaps persistent pin {pin.name!r} "
                    f"[{hex(pin_span.base_ptr)}, {hex(pin_span.end_ptr)})"
                )

    if post_freeze_compiles > 0:
        errors.append(
            f"POST_FREEZE_RECOMPILE: observed {post_freeze_compiles} static-kernel compilation(s) "
            "after graph capture/recapture freeze"
        )

    for lease in released_leases:
        if lease.holders:
            errors.append(
                f"DANGLING_WORKSPACE_LEASE: workspace {lease.workspace_id!r} still held by {sorted(lease.holders)}"
            )
        if not lease.freed:
            warnings.append(f"WORKSPACE_UNFREED: workspace {lease.workspace_id!r} has 0 holders but freed=False")

    ok = not errors
    return PersistentPoolAuditReport(
        ok=ok,
        verdict="GLC_POOL_AUDIT_OK" if ok else "GLC_POOL_AUDIT_FAILED",
        checked_pins=len(after_list),
        checked_ephemeral_spans=len(ephemeral_list),
        post_freeze_compiles=int(post_freeze_compiles),
        errors=errors,
        warnings=warnings,
    )


class VllmAscendRuntimeAdapter:
    """Duck-typed GraphParticipant adapter for any live vllm-ascend manager.

    Wraps Target FULL, Piecewise/Inner, Draft (AR/MTP/DFlash/DSpark), or
    Encoder managers without mutating the immutable CaptureBlueprint on
    specialization passes, and binds ephemeral WorkspaceLease ownership cleanly.
    """

    def __init__(
        self,
        *,
        participant_id: str,
        kind: GraphKind,
        blueprint: CaptureBlueprint,
        capture_fn: Callable[[int, CaptureBlueprint], SpecializedPlan],
        release_fn: Callable[[ReleaseReason], int],
        pins_fn: Callable[[], Iterable[PersistentAddressPin]] = lambda: (),
        validate_fn: Callable[[ReleaseReason, CaptureBlueprint | None], list[str]] | None = None,
        workspace_leases: Iterable[WorkspaceLease] = (),
    ) -> None:
        self.participant_id = participant_id
        self.kind = kind
        self.state = LifecycleState.UNINITIALIZED
        self._blueprint = blueprint
        self._capture_fn = capture_fn
        self._release_fn = release_fn
        self._pins_fn = pins_fn
        self._validate_fn = validate_fn
        self._leases = list(workspace_leases)
        self._active_graphs = 0

    def immutable_blueprint(self) -> CaptureBlueprint:
        return self._blueprint

    def validate_transition(
        self,
        reason: ReleaseReason,
        new_blueprint: CaptureBlueprint | None = None,
    ) -> list[str]:
        if self._validate_fn is None:
            return []
        return list(self._validate_fn(reason, new_blueprint))

    def release_graphs(self, reason: ReleaseReason) -> int:
        released = int(self._release_fn(reason))
        for lease in self._leases:
            lease.release(self.participant_id)
        self._active_graphs = 0
        self.state = LifecycleState.RELEASED
        return released

    def capture_graphs(
        self,
        pool_generation: int,
        blueprint: CaptureBlueprint,
    ) -> SpecializedPlan:
        for lease in self._leases:
            lease.acquire(self.participant_id)
        plan = self._capture_fn(pool_generation, blueprint)
        self._active_graphs = len(plan.active_descriptors)
        self.state = LifecycleState.CAPTURED
        return plan

    def active_graph_count(self) -> int:
        return self._active_graphs

    def persistent_pins(self) -> tuple[PersistentAddressPin, ...]:
        return tuple(self._pins_fn())


_RE_DISARMED = re.compile(r"(\d+)\s+graph\(s\)\s+disarmed|static[-_ ]kernel.*froze|freeze.*static[-_ ]kernel", re.I)
_RE_POST_FREEZE = re.compile(r"post_freeze_compiles\s*=\s*(\d+)", re.I)
_RE_REBASE_OK = re.compile(r"storage_offset\s*=\s*0|dlpack.*rebase|zero[-_ ]offset", re.I)
_RE_LIVE_COMPILE = re.compile(r"Compiling static kernel|start compile static kernel", re.I)
_RE_FATAL_GRAPH = re.compile(
    r"WORKSPACE_USE_AFTER_FREE|ACL_ERROR_RT_MEMORY_ADDRESS_UNALIGNED|invalid device pointer|"
    r"graph_task_update.*mismatch|use[- ]after[- ]free",
    re.I,
)


def audit_worker_log_for_recapture_invariants(
    log_text: str,
    *,
    require_freeze_witness: bool = True,
) -> dict[str, Any]:
    """Audit real Atlas A3 worker logs for Track G-LC Phase 2 invariants."""
    lines = log_text.splitlines()
    freeze_line_idx: int | None = None
    post_freeze_reported: list[int] = []
    compile_lines: list[int] = []
    fatal_hits: list[str] = []
    rebase_witness = False

    for idx, line in enumerate(lines, 1):
        if _RE_DISARMED.search(line) and freeze_line_idx is None:
            freeze_line_idx = idx
        m_pf = _RE_POST_FREEZE.search(line)
        if m_pf:
            post_freeze_reported.append(int(m_pf.group(1)))
            if freeze_line_idx is None:
                freeze_line_idx = idx
        if _RE_REBASE_OK.search(line):
            rebase_witness = True
        if _RE_LIVE_COMPILE.search(line):
            compile_lines.append(idx)
        if _RE_FATAL_GRAPH.search(line):
            fatal_hits.append(f"L{idx}: {line.strip()[:140]}")

    post_freeze_log_compiles = (
        sum(1 for ln in compile_lines if ln > freeze_line_idx) if freeze_line_idx is not None else 0
    )
    reported_max_pf = max(post_freeze_reported, default=0)
    total_post_freeze = max(post_freeze_log_compiles, reported_max_pf)

    errors: list[str] = []
    warnings: list[str] = []
    if require_freeze_witness and freeze_line_idx is None:
        errors.append("MISSING_FREEZE_WITNESS: no #27248 post-capture static-kernel freeze marker found in log")
    if total_post_freeze > 0:
        errors.append(
            f"POST_FREEZE_RECOMPILE: detected {total_post_freeze} static-kernel compilation(s) after freeze"
        )
    if fatal_hits:
        errors.extend(f"FATAL_GRAPH_SIGNAL: {h}" for h in fatal_hits)
    if not rebase_witness:
        warnings.append("NO_KV_REBASE_LOG_LINE: log did not explicitly print #27261 zero-offset witness")

    ok = not errors
    return {
        "ok": ok,
        "verdict": "GLC_LOG_AUDIT_OK" if ok else "GLC_LOG_AUDIT_FAILED",
        "freeze_witness_line": freeze_line_idx,
        "kv_zero_offset_witness": rebase_witness,
        "pre_freeze_compile_events": len(compile_lines) - post_freeze_log_compiles,
        "post_freeze_compiles": total_post_freeze,
        "fatal_signals": fatal_hits,
        "errors": errors,
        "warnings": warnings,
    }
