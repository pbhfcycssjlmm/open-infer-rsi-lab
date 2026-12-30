# SPDX-License-Identifier: Apache-2.0
"""Adaptive Zipf Prefix Affinity + Cold-Leader Stagger + Tidal Elastic PD policy.

Distilled from Arena R2 SmartRouter v7g for zero-conflict evaluation and future
integration into `open-infer-rsi-lab/router/` (Rust `rsi-pd-router`).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import Any

# Default 16-die 7P-27T monotonic-ramp cohort caps (7 pure-P dies + 9 decode tiers = 96).
DEFAULT_16DIE_7P_27T_CAPS: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 0,
    4, 5, 6, 7, 8, 10, 13, 16, 27,
)


def extract_request_features(body: bytes) -> tuple[str | None, int, bool, bool]:
    """Return (prefix_key, est_tokens, has_image, is_stream) from OpenAI chat JSON."""
    try:
        obj = json.loads(body)
    except Exception:
        return None, 128, False, False
    is_stream = bool(obj.get("stream", False))
    msgs = obj.get("messages")
    if not isinstance(msgs, list):
        return None, 128, False, is_stream
    text_parts: list[str] = []
    has_image = False
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif ptype in ("image_url", "image", "input_image"):
                    has_image = True
    full_text = "\n".join(text_parts)
    est_tokens = max(16, len(full_text) // 4 + (128 if has_image else 0))
    prefix_key: str | None = None
    if len(full_text) >= 2048:
        prefix_key = hashlib.blake2b(
            full_text[:4096].encode("utf-8", errors="ignore"), digest_size=12
        ).hexdigest()
    return prefix_key, est_tokens, has_image, is_stream


@dataclass(frozen=True)
class SmartRouterConfig:
    mm_stagger_s: float = 0.15
    text_stagger_s: float = 0.04
    long_token_thresh: int = 2200
    short_token_thresh: int = 1800
    heavy_cold_thresh: int = 6000
    cold_gate: int = 2
    mixed_cold_gate: int = 2
    decode_pack_cap: int = 10
    tidal_prefill_dies: int = 7
    tidal_tier_caps: tuple[int, ...] | None = None
    storm_waiter_thresh: int = 24
    fastdrain_wait_s: float = 0.0
    mm_warm_cap: int = 6


@dataclass
class BackendState:
    idx: int
    url: str
    inflight: int = 0
    prefill_active: int = 0
    prefill_tokens: int = 0
    long_active: int = 0
    short_active: int = 0
    mm_active: int = 0
    cold_leaders: int = 0
    assigned_prefixes: int = 0
    heavy_cold_active: int = 0
    heavy_prefill_active: int = 0
    tidal_short_assigned: int = 0
    total_reqs: int = 0


class SmartRouterPolicy:
    """Stateful scheduler implementing Zipf prefix pinning, stagger, and Elastic PD."""

    def __init__(self, backends: list[str], cfg: SmartRouterConfig | None = None) -> None:
        self.cfg = cfg or SmartRouterConfig()
        self.backends = [BackendState(i, u.rstrip("/")) for i, u in enumerate(backends)]
        self.n = len(self.backends)
        if self.n <= 0:
            raise ValueError("SmartRouterPolicy requires at least one backend")
        caps = self.cfg.tidal_tier_caps
        self.tidal_tier_caps = list(caps) if (caps and len(caps) == self.n) else None
        self.tidal_prefill_dies = max(0, min(self.n - 1, self.cfg.tidal_prefill_dies))
        self._rr = 0
        self.prefix_homes: dict[str, dict[int, float]] = {}
        self._heavy_slot_event: asyncio.Event | None = None
        self._heavy_waiters = 0
        self._in_tidal_storm = False
        self.stats: dict[str, int] = {
            "total_chat": 0, "prefix_hits": 0, "mm_staggers": 0, "text_staggers": 0,
            "cold_gated": 0, "cold_waited": 0, "tidal_storms": 0, "tidal_packs": 0,
            "fastdrains": 0, "short_routed": 0, "long_routed": 0, "resets": 0,
        }

    def bind_event_loop(self) -> None:
        self._heavy_slot_event = asyncio.Event()

    def clear_prefix_cache_state(self) -> None:
        self.prefix_homes.clear()
        self._in_tidal_storm = False
        for b in self.backends:
            b.cold_leaders = 0
            b.assigned_prefixes = 0
            b.tidal_short_assigned = 0
        self.stats["resets"] += 1

    def notify_heavy_slot(self) -> None:
        if self._heavy_slot_event is not None:
            self._heavy_slot_event.set()

    def next_rr(self) -> int:
        val = self._rr
        self._rr = (self._rr + 1) % self.n
        return val

    def select_backend(
        self, prefix_key: str | None, est_tokens: int, has_image: bool
    ) -> tuple[BackendState | None, bool, float]:
        """Return (backend_or_none_if_heavy_queue, is_prefix_hit, micro_stagger_s)."""
        total_inflight = sum(b.inflight for b in self.backends)
        fair_share = math.ceil((total_inflight + 1) / self.n)
        rr0 = self.next_rr()

        # Case 1: Short interactive request -> strict HoL isolation / tidal tier packing
        if est_tokens < self.cfg.short_token_thresh and prefix_key is None:
            self.stats["short_routed"] += 1
            if self._in_tidal_storm and self.tidal_tier_caps is not None:
                for b in self.backends:
                    cap_i = self.tidal_tier_caps[b.idx]
                    if cap_i > 0 and b.tidal_short_assigned < cap_i:
                        b.tidal_short_assigned += 1
                        self.stats["tidal_packs"] += 1
                        return b, False, 0.0
            elif self._in_tidal_storm and self.tidal_prefill_dies > 0:
                dec_pool = self.backends[self.tidal_prefill_dies:]
                open_dec = [b for b in dec_pool if 0 < b.short_active < self.cfg.decode_pack_cap]
                if open_dec:
                    best = min(
                        open_dec,
                        key=lambda b: (
                            b.heavy_prefill_active * 50000.0
                            + b.heavy_cold_active * 10000.0
                            - b.short_active * 1000.0,
                            b.idx,
                        ),
                    )
                    self.stats["tidal_packs"] += 1
                    return best, False, 0.0
                fresh_dec = [b for b in dec_pool if b.short_active == 0]
                if fresh_dec:
                    best = min(
                        fresh_dec,
                        key=lambda b: (
                            b.heavy_prefill_active * 50000.0
                            + b.heavy_cold_active * 10000.0
                            + b.prefill_tokens * 4.0,
                            b.idx,
                        ),
                    )
                    self.stats["tidal_packs"] += 1
                    return best, False, 0.0
            best = min(
                self.backends,
                key=lambda b: (
                    b.prefill_tokens * 8.0
                    + b.long_active * 4000.0
                    + b.prefill_active * 1200.0
                    + b.inflight * 900.0,
                    (b.idx - rr0) % self.n,
                ),
            )
            return best, False, 0.0

        # Case 2: Long or shared-prefix request -> Adaptive Zipf Prefix Pinning
        self.stats["long_routed"] += 1
        now = time.monotonic()
        k_prefixes = len(self.prefix_homes)
        if has_image:
            cap = max(self.cfg.mm_warm_cap, fair_share)
        elif k_prefixes <= 2:
            cap = max(6, fair_share)
        else:
            unused = sum(1 for b in self.backends if b.assigned_prefixes == 0 and b.inflight == 0)
            cap = 15 if unused >= 6 else (22 if unused >= 1 else 24)

        if prefix_key is not None:
            homes = self.prefix_homes.get(prefix_key)
            if homes:
                cands = [self.backends[i] for i in homes if self.backends[i].inflight < cap]
                if cands:
                    best = min(
                        cands,
                        key=lambda b: (b.inflight * 1000.0 + b.prefill_active * 500.0, (b.idx - rr0) % self.n),
                    )
                    self.stats["prefix_hits"] += 1
                    stagger = 0.0
                    if has_image and self.cfg.mm_stagger_s > 0:
                        elapsed = now - homes[best.idx]
                        if elapsed < self.cfg.mm_stagger_s:
                            stagger = self.cfg.mm_stagger_s - elapsed
                            self.stats["mm_staggers"] += 1
                    elif (not has_image) and self.cfg.text_stagger_s > 0:
                        elapsed = now - homes[best.idx]
                        if elapsed < self.cfg.text_stagger_s:
                            stagger = self.cfg.text_stagger_s - elapsed
                            self.stats["text_staggers"] += 1
                    return best, True, stagger

        if est_tokens >= self.cfg.heavy_cold_thresh:
            return None, False, 0.0

        best = min(
            self.backends,
            key=lambda b: (
                b.assigned_prefixes * 100000.0
                + b.cold_leaders * 30000.0
                + b.inflight * 5000.0
                + b.prefill_tokens * 2.0
                + b.short_active * 2500.0,
                (b.idx - rr0) % self.n,
            ),
        )
        if prefix_key is not None and est_tokens >= self.cfg.long_token_thresh:
            homes = self.prefix_homes.setdefault(prefix_key, {})
            if best.idx not in homes:
                homes[best.idx] = now
                best.assigned_prefixes += 1
        return best, False, 0.0

    def can_take_heavy(self, b: BackendState) -> bool:
        if b.heavy_prefill_active >= 1:
            return False
        cap_h = self.cfg.mixed_cold_gate if (self._in_tidal_storm and b.short_active > 0) else self.cfg.cold_gate
        return b.heavy_cold_active < cap_h

    def pick_eligible_heavy_backend(self, rr0: int) -> BackendState | None:
        cands = [x for x in self.backends if self.can_take_heavy(x)]
        if not cands:
            return None
        return min(
            cands,
            key=lambda x: (
                (
                    (300000.0 - x.short_active * 5000.0 if x.short_active > 0 else 0.0)
                    if (self._in_tidal_storm and self.tidal_tier_caps is not None)
                    else x.short_active * 150000.0
                )
                + (100000.0 if (x.assigned_prefixes > 0 and x.long_active > 0) else 0.0)
                + x.heavy_cold_active * 40000.0
                + x.cold_leaders * 25000.0
                + x.inflight * 5000.0
                + x.prefill_tokens * 2.0,
                (x.idx - rr0) % self.n,
            ),
        )

    async def acquire_heavy_slot(
        self, rr0: int, prefix_key: str | None, est_tokens: int
    ) -> tuple[BackendState, float]:
        assert self._heavy_slot_event is not None
        t0 = time.monotonic()
        waited = False
        while True:
            b = self.pick_eligible_heavy_backend(rr0)
            if b is not None:
                b.heavy_prefill_active += 1
                b.heavy_cold_active += 1
                if prefix_key is not None and est_tokens >= self.cfg.long_token_thresh:
                    homes = self.prefix_homes.setdefault(prefix_key, {})
                    if b.idx not in homes:
                        homes[b.idx] = time.monotonic()
                        b.assigned_prefixes += 1
                self.stats["cold_gated"] += 1
                if waited:
                    self.stats["cold_waited"] += 1
                return b, time.monotonic() - t0
            waited = True
            self._heavy_waiters += 1
            if (not self._in_tidal_storm) and self._heavy_waiters >= self.cfg.storm_waiter_thresh:
                self._in_tidal_storm = True
                self.stats["tidal_storms"] += 1
            self._heavy_slot_event.clear()
            try:
                await self._heavy_slot_event.wait()
            finally:
                self._heavy_waiters -= 1
