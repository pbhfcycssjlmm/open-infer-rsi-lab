---
name: exec-ppt-report
description: Generate high-DPI, standalone 1080P paginated HTML presentations for inference optimization campaigns without rigid template lock-in. Use when summarizing results for leadership, customers, or architectural reviews.
---

# Executive & Technical HTML PPT Reporting Skill

## Anti-Template-Rot Principle
- **Never force every report into a fixed multi-act script.** Adapt the story arc to the real audience, the actual breakthroughs (or negative findings), and the decision needed today.
- Choose structure dynamically; omit, merge, or reorder sections whenever doing so makes the argument sharper and more honest.

## Non-Negotiable Invariants
1. **Plain-Language Clarity + Technical Precision**: Any reader (executive, customer architect, or kernel engineer) should immediately see **what each optimization did**, **what concrete bottleneck it removed**, and **how much it moved the needle**. Avoid unexplained internal jargon.
2. **Design Thinking Backed by Code**: When presenting model positioning, availability safeguards, or benchmark methodology, verify each claim maps directly to implemented code, tests, or scripts in the serving repository.
3. **Honest Evidence Hygiene**:
   - Explicitly distinguish **Verified Production Baseline**, **In-Progress / Under-Validation** items, and **Ruled-Out Discards**; never blur unverified projections with measured hardware runs.
   - Zero speculative numbers, zero skipped failure modes, and strict desensitization (zero IPs, hostnames, credentials, or local filesystem paths).
4. **1080P Standalone HTML Deck Standard**:
   - Crisp `16:9` (`1920x1080` reference aspect) paginated slide layout with keyboard/button navigation, clean inline SVG charts (no broken external CDNs), high contrast, and zero text overlap or clipping.

## Optional Narrative Patterns (Mix Freely, Never Dogma)
- **Pattern A — Milestone / Leadership Sync**: Strategic framing (why this workload & design philosophy) → verified scenario wins (spotlighting what is actively in-flight) → engineering depth & rigor → quantified forward headroom.
- **Pattern B — Customer Selection & Architecture Proof**: Model positioning & target workload → Hybrid vs PD deployment sizing for different machine scales → throughput × latency × availability proof → TCO/SLA guidance.
- **Pattern C — Engineering Postmortem / RFC / Deep-Dive**: Physical profiling bottleneck → root cause & eliminated hypotheses → clean opt-in fix & exact verification bounds.
