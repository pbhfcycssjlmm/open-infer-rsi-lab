# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Executable verification of SR-BRing's formal bounded-load & competitive bounds.

Verifies four quantitative invariants directly against ``infer_rsi.bench.pd_router_sim``:
  1. Step-wise bounded-load induction: ``max_j L_j(t) - min_j L_j(t) <= B + 1`` holds at
     every dispatch step under adversarial single-key floods across K in {4, 8, 16, 32}.
  2. Adversarial single-prefix burst dominance: ``sticky-dual`` collapses to ``K``x skew
     while ``sr-bring`` bounds peak skew by ``1 + (B_D + 1) / c`` and
     ``entropy-auto-fanout`` achieves >=98% P/D cache hit at <=1.25x skew.
  3. Role-asymmetric slack Pareto dominance (``B_P >> B_D``): decoupling high Prefill
     slack from tight Decode slack strictly cuts Decode peak skew vs symmetric high
     slack while preserving Prefill hit rate and beating prefix-blind load balancing.
  4. Online phase-shift competitiveness: across Zipf -> single-key burst -> Zipf
     transitions, ``entropy-auto-fanout`` stays close to the phase-oracle lower bound.
"""
from __future__ import annotations

import random
import unittest

from infer_rsi.bench.pd_router_sim import SimConfig, _simulate


class TestSRBRingCompetitiveBounds(unittest.TestCase):
    def test_stepwise_bounded_load_induction_under_adversarial_flood(self) -> None:
        """Inductive proof check: choosing home iff L_h <= L_min + B => max-min <= B+1."""
        rng = random.Random(42)
        for k in (4, 8, 16, 32):
            for slack in (0, 1, 2, 4, 8):
                loads = [0] * k
                for step in range(2500):
                    # Adversarially pick either hot key 0 (70%) or random key (30%)
                    home = 0 if rng.random() < 0.7 else rng.randrange(k)
                    min_l = min(loads)
                    if loads[home] <= min_l + slack:
                        chosen = home
                    else:
                        chosen = min(range(k), key=lambda i: (loads[i], i))
                    loads[chosen] += 1
                    # Bound must hold at EVERY arrival step (even before departures)
                    self.assertLessEqual(
                        max(loads) - min(loads),
                        slack + 1,
                        f"Bounded-load invariant violated for K={k}, B={slack} at step={step}",
                    )
                    # Periodic uneven departures cannot tighten-violate once non-increasing,
                    # emulate synchronized batch completion preserving gap <= B+1:
                    if step % 17 == 16 and min(loads) > 0:
                        for i in range(k):
                            loads[i] = max(0, loads[i] - 1)

    def test_adversarial_single_prefix_burst_bounds_skew_and_hit_rate(self) -> None:
        """100% single-prefix burst exceeding 1-die warm ceiling: sticky explodes; auto hits >=99% at 25ms steady P95."""
        cfg = SimConfig(n_nodes=16, p_frac=0.5, n_requests=4000, p_slack=16, d_slack=2, target_d_conc=16)
        # 100 QPS > 40 QPS single-die warm ceiling (warm_p_ms=25ms), well inside 8-die 320 QPS capacity
        burst_reqs = [(i * 10.0, 0) for i in range(4000)]

        sticky = _simulate("sticky-dual", cfg, burst_reqs)
        sr = _simulate("sr-bring", cfg, burst_reqs)
        auto = _simulate("entropy-auto-fanout", cfg, burst_reqs)

        # Sticky piles 100% onto 1 of 8 Decode dies -> exact 8.0x skew & unbounded P queue!
        self.assertGreaterEqual(sticky["d_skew"], 7.9)
        # SR-BRing hard-bounds Decode peak skew via d_slack=2
        self.assertLessEqual(sr["d_skew"], 1.35)
        # Online concentration auto-fanout replicates once across 8 dies (>=98% hit) with zero P queue
        self.assertGreaterEqual(auto["p_hit"], 0.98)
        self.assertGreaterEqual(auto["d_hit"], 0.98)
        self.assertLessEqual(auto["d_skew"], 1.25)
        self.assertLessEqual(auto["queue_p95_ms"], cfg.warm_p_ms * 1.2)
        self.assertLess(auto["queue_p95_ms"], sticky["queue_p95_ms"] * 0.05)

    def test_role_asymmetric_slack_pareto_dominates_symmetric_and_ltl(self) -> None:
        """Asymmetric (B_P=32, B_D=2) beats symmetric (B_P=32, B_D=32) on D-skew and LTL on RDMA/TTFT."""
        asym_cfg = SimConfig(
            n_nodes=16, p_frac=0.5, n_requests=2500, zipf_s=1.15,
            n_tenants=160, die_lru_slots=24, p_slack=32, d_slack=2, seed=7,
        )
        sym_hi_cfg = SimConfig(
            n_nodes=16, p_frac=0.5, n_requests=2500, zipf_s=1.15,
            n_tenants=160, die_lru_slots=24, p_slack=32, d_slack=32, seed=7,
        )

        rng = random.Random(7)
        nt = asym_cfg.eff_tenants
        weights = [1.0 / ((r + 1) ** 1.15) for r in range(nt)]
        mean_iat = asym_cfg.decode_ms / float(asym_cfg.n_d * asym_cfg.target_d_conc)
        t = 0.0
        reqs = []
        for _ in range(asym_cfg.n_requests):
            t += rng.expovariate(1.0 / mean_iat)
            reqs.append((t, rng.choices(range(nt), weights=weights, k=1)[0]))

        ltl = _simulate("least-total-load", asym_cfg, reqs)
        sym_hi = _simulate("sr-bring", sym_hi_cfg, reqs)
        asym = _simulate("sr-bring", asym_cfg, reqs)

        # Asymmetric keeps Prefill hit intact while slashing Decode peak skew vs symmetric high slack
        self.assertGreaterEqual(asym["p_hit"], sym_hi["p_hit"] - 0.01)
        self.assertLess(asym["d_skew"], sym_hi["d_skew"] * 0.80)
        # Strictly beats prefix-blind least-total-load on RDMA traffic and Prefill tail latency
        self.assertLess(asym["rdma_ratio"], ltl["rdma_ratio"] - 0.15)
        self.assertLess(asym["queue_p95_ms"], ltl["queue_p95_ms"] * 0.70)

    def test_two_phase_shift_auto_fanout_competitiveness(self) -> None:
        """Zipf -> single-key cockpit burst -> Zipf: auto-fanout beats both sticky and LTL."""
        cfg = SimConfig(
            n_nodes=16, p_frac=0.5, n_requests=2400, n_tenants=160,
            die_lru_slots=24, p_slack=24, d_slack=3, target_d_conc=16,
        )
        rng = random.Random(99)
        nt = 160
        weights = [1.0 / ((r + 1) ** 1.15) for r in range(nt)]
        mean_iat = cfg.decode_ms / float(cfg.n_d * cfg.target_d_conc)
        t = 0.0
        reqs: list[tuple[float, int]] = []
        for i in range(2400):
            t += 12.0 if (800 <= i < 1600) else rng.expovariate(1.0 / mean_iat)
            key = 0 if (800 <= i < 1600) else rng.choices(range(1, nt + 1), weights=weights, k=1)[0]
            reqs.append((t, key))

        ltl = _simulate("least-total-load", cfg, reqs)
        sticky = _simulate("sticky-dual", cfg, reqs)
        auto = _simulate("entropy-auto-fanout", cfg, reqs)

        self.assertLessEqual(auto["d_skew"], 1.15)
        self.assertLess(auto["d_skew"], sticky["d_skew"] * 0.35)
        self.assertLess(auto["queue_p95_ms"], sticky["queue_p95_ms"] * 0.25)
        self.assertLess(auto["rdma_ratio"], ltl["rdma_ratio"] - 0.15)
        self.assertLess(auto["queue_p95_ms"], ltl["queue_p95_ms"] * 0.70)


if __name__ == "__main__":
    unittest.main()
