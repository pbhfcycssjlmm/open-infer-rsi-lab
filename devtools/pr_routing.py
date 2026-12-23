# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACM-ICPC Optimal Committer Aggregation & Fault-Tolerant PR Routing Tool.

Extracts exact minimum-reviewer PR routing into a standalone zero-dependency
maintainer CLI (`python3 -m devtools pr-route`) combining three classic algorithms:
  1. Exact Bitmask Branch-and-Bound Minimum Set Cover (dominated-set pruning +
     MRV branching + admissible fractional lower bound ceil(|U'| / max_gain)).
  2. Binary Search + Dinic Max-Flow (provably optimal min-max reviewer load L*).
  3. SPFA Min-Cost Max-Flow (convex load balancing + green-CI batch cohesion)
     with single-owner Articulation-PR detection and de-personalized Markdown.
"""

from __future__ import annotations

import collections
import fnmatch
import math
from pathlib import Path
from typing import Any


def _popcnt(mask: int) -> int:
    return bin(mask).count("1")


def parse_codeowners(text: str) -> list[tuple[str, list[str]]]:
    """Parse GitHub CODEOWNERS rules into ordered (pattern, owners) pairs."""
    rules: list[tuple[str, list[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        pat = parts[0]
        owners = [p.lstrip("@") for p in parts[1:] if p.startswith("@") and not p.endswith("[bot]")]
        if owners:
            rules.append((pat, owners))
    return rules


def match_codeowners(filepath: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    """Resolve GitHub CODEOWNERS (last matching pattern wins)."""
    fp = "/" + filepath.lstrip("/")
    matched: list[str] = []
    for pat, owners in rules:
        if pat == "*":
            matched = owners
        elif pat.endswith("/"):
            pref = pat if pat.startswith("/") else "/" + pat
            if fp.startswith(pref):
                matched = owners
        elif pat.startswith("/"):
            if fnmatch.fnmatch(fp, pat) or fp.startswith(pat.rstrip("/") + "/"):
                matched = owners
        else:
            if fnmatch.fnmatch(fp.lstrip("/"), pat) or fnmatch.fnmatch(Path(fp).name, pat):
                matched = owners
    return list(matched)


def exact_min_set_cover(
    n_items: int,
    mask_map: dict[str, int],
) -> tuple[int, list[int], dict[int, list[str]], list[list[int]]]:
    """Exact Bitmask BnB unweighted Minimum Set Cover.

    Returns (k_star, non_dominated_masks, equal_mask_peers, optimal_solutions).
    """
    if n_items <= 0:
        return 0, [], {}, [[]]
    full = (1 << n_items) - 1
    by_mask: dict[int, list[str]] = collections.defaultdict(list)
    for owner, m in mask_map.items():
        m_clean = m & full
        if m_clean:
            by_mask[m_clean].append(owner)
    for peers in by_mask.values():
        peers.sort()

    # Dominated-set pruning: discard m1 if some strictly larger superset m2 exists.
    masks = sorted(by_mask.keys(), key=lambda m: -_popcnt(m))
    kept: list[int] = []
    for m in masks:
        if any((m & km) == m and km != m for km in kept):
            continue
        kept.append(m)

    union_all = 0
    for m in kept:
        union_all |= m
    if union_all != full:
        raise ValueError("Uncoverable PR item(s) detected: union of candidate sets != universe.")

    item_cover: list[list[int]] = [[] for _ in range(n_items)]
    for idx, m in enumerate(kept):
        mm = m
        while mm:
            lsb = mm & -mm
            item_cover[lsb.bit_length() - 1].append(idx)
            mm ^= lsb

    # Greedy upper bound
    rem = full
    ub = 0
    while rem:
        pick = max(kept, key=lambda m: _popcnt(m & rem))
        rem &= ~pick
        ub += 1

    best_k = ub
    opt_solutions: list[list[int]] = []

    def dfs(unc: int, chosen: list[int]) -> None:
        nonlocal best_k, opt_solutions
        if unc == 0:
            if len(chosen) < best_k:
                best_k = len(chosen)
                opt_solutions = [list(chosen)]
            elif len(chosen) == best_k and len(opt_solutions) < 32:
                opt_solutions.append(list(chosen))
            return
        if len(chosen) >= best_k:
            return
        max_g = max(_popcnt(m & unc) for m in kept)
        lb = math.ceil(_popcnt(unc) / max_g)
        if len(chosen) + lb > best_k:
            return

        # MRV: branch on uncovered PR covered by fewest sets.
        best_bit, best_deg = -1, 10**9
        mm = unc
        while mm:
            lsb = mm & -mm
            bit = lsb.bit_length() - 1
            deg = len(item_cover[bit])
            if deg < best_deg:
                best_deg, best_bit = deg, bit
                if deg == 1:
                    break
            mm ^= lsb

        for k in sorted(item_cover[best_bit], key=lambda idx: -_popcnt(kept[idx] & unc)):
            chosen.append(k)
            dfs(unc & ~kept[k], chosen)
            chosen.pop()

    dfs(full, [])
    return best_k, kept, dict(by_mask), opt_solutions


def min_max_load_dinic(n_items: int, bucket_masks: list[int]) -> tuple[int, list[list[int]]]:
    """Binary Search + Dinic Max-Flow finding provably optimal min-max load L*."""
    k = len(bucket_masks)
    if n_items == 0 or k == 0:
        return 0, [[] for _ in range(k)]

    def solve_for_cap(cap_limit: int) -> list[list[int]] | None:
        src, b0, p0, sink = 0, 1, 1 + k, 1 + k + n_items
        nv = sink + 1
        adj: list[list[list[int]]] = [[] for _ in range(nv)]

        def add_edge(u: int, v: int, c: int) -> None:
            adj[u].append([v, c, len(adj[v])])
            adj[v].append([u, 0, len(adj[u]) - 1])

        for i, m in enumerate(bucket_masks):
            add_edge(src, b0 + i, cap_limit)
            for j in range(n_items):
                if (m >> j) & 1:
                    add_edge(b0 + i, p0 + j, 1)
        for j in range(n_items):
            add_edge(p0 + j, sink, 1)

        flow = 0
        while True:
            lvl = [-1] * nv
            lvl[src] = 0
            q = collections.deque([src])
            while q:
                u = q.popleft()
                for v, c, _ in adj[u]:
                    if c > 0 and lvl[v] < 0:
                        lvl[v] = lvl[u] + 1
                        q.append(v)
            if lvl[sink] < 0:
                break
            it = [0] * nv

            def dfs_flow(u: int, pushed_max: int) -> int:
                if u == sink:
                    return pushed_max
                while it[u] < len(adj[u]):
                    e = adj[u][it[u]]
                    v, c, rev = e
                    if c > 0 and lvl[v] == lvl[u] + 1:
                        pushed = dfs_flow(v, min(pushed_max, c))
                        if pushed:
                            e[1] -= pushed
                            adj[v][rev][1] += pushed
                            return pushed
                    it[u] += 1
                return 0

            while True:
                p = dfs_flow(src, 10**9)
                if not p:
                    break
                flow += p

        if flow != n_items:
            return None
        return [[v - p0 for v, c, _ in adj[b0 + i] if p0 <= v < sink and c == 0] for i in range(k)]

    lo, hi = 1, n_items
    best_assign: list[list[int]] = []
    while lo < hi:
        mid = (lo + hi) // 2
        res = solve_for_cap(mid)
        if res is not None:
            hi = mid
            best_assign = res
        else:
            lo = mid + 1
    if not best_assign:
        best_assign = solve_for_cap(lo) or [[] for _ in range(k)]
    return lo, best_assign


def balanced_green_mcmf(
    n_items: int,
    bucket_masks: list[int],
    cap_limit: int,
    green_flags: list[bool],
) -> list[list[int]]:
    """SPFA Min-Cost Max-Flow smoothing load <= cap_limit & clustering green PRs."""
    k = len(bucket_masks)
    src, b0, p0, sink = 0, 1, 1 + k, 1 + k + n_items
    nv = sink + 1
    adj: list[list[list[int]]] = [[] for _ in range(nv)]

    def add_edge(u: int, v: int, cap: int, cost: int) -> None:
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])

    # Convex slot penalty balances bucket sizes evenly up to cap_limit.
    for i in range(k):
        for s in range(cap_limit):
            add_edge(src, b0 + i, 1, s * s)
    for i, m in enumerate(bucket_masks):
        for j in range(n_items):
            if (m >> j) & 1:
                # Pack green PRs toward lower-indexed buckets so ready bundles emerge cleanly.
                c = (-6 + i) if green_flags[j] else (6 - i)
                add_edge(b0 + i, p0 + j, 1, c)
    for j in range(n_items):
        add_edge(p0 + j, sink, 1, 0)

    inf = 10**18
    while True:
        dist = [inf] * nv
        inq = [False] * nv
        pv = [-1] * nv
        pe = [-1] * nv
        dist[src] = 0
        q = collections.deque([src])
        inq[src] = True
        while q:
            u = q.popleft()
            inq[u] = False
            for ei, (v, cap, cost, _rev) in enumerate(adj[u]):
                if cap > 0 and dist[u] + cost < dist[v]:
                    dist[v] = dist[u] + cost
                    pv[v], pe[v] = u, ei
                    if not inq[v]:
                        inq[v] = True
                        q.append(v)
        if dist[sink] == inf:
            break
        v = sink
        while v != src:
            u, ei = pv[v], pe[v]
            rev = adj[u][ei][3]
            adj[u][ei][1] -= 1
            adj[v][rev][1] += 1
            v = u

    return [[v - p0 for v, cap, _c, _r in adj[b0 + i] if p0 <= v < sink and cap == 0] for i in range(k)]


def _is_withdrawn_pr(pr: dict[str, Any]) -> bool:
    cstate = str(pr.get("copy_state") or "").strip().lower()
    pstate = str(pr.get("state") or "").strip().lower()
    return cstate in ("withdrawn", "closed", "deprecated", "archived") or pstate == "closed"


def _build_withdrawn_entry(pr: dict[str, Any]) -> dict[str, Any]:
    raw_tags = [str(t).strip() for t in (pr.get("tags") or []) if str(t).strip()]
    return {
        "num": int(pr["num"]),
        "icon": "⚪",
        "withdrawn": True,
        "title": str(pr.get("title", "")),
        "summary": str(pr.get("summary") or pr.get("title", "")),
        "close_reason": str(pr.get("close_reason") or "上游旧路径下线，主动关闭并留存本地，不参与筛选"),
        "domain_bucket": str(pr.get("domain_bucket") or pr.get("bucket_label") or "General").strip(),
        "tags": raw_tags,
    }


def build_committer_routing_plan(
    prs: list[dict[str, Any]],
    *,
    codeowners_text: str | None = None,
    global_maintainers: tuple[str, ...] = ("wangxiyuan", "wenjun91", "weijinqian0", "freyfwt", "zhenwenqi2024", "Tflowers-0129"),
    group_by: str = "algo",
) -> dict[str, Any]:
    """Compute exact optimal minimum-bucket, load-balanced, fault-tolerant routing plan."""
    rules = parse_codeowners(codeowners_text) if codeowners_text else []
    active_prs = [pr for pr in prs if not _is_withdrawn_pr(pr)]
    withdrawn_entries = [_build_withdrawn_entry(pr) for pr in prs if _is_withdrawn_pr(pr)]
    n = len(active_prs)
    resolved_owners: list[list[str]] = []
    owner_mask: dict[str, int] = collections.defaultdict(int)
    green_flags: list[bool] = []
    articulation_prs: list[dict[str, Any]] = []

    for i, pr in enumerate(active_prs):
        owners = list(pr.get("src_owners") or [])
        if not owners and rules and pr.get("files"):
            src_set: set[str] = set()
            all_set: set[str] = set()
            for fn in pr["files"]:
                ow = match_codeowners(fn, rules)
                all_set.update(ow)
                if not fn.startswith("tests/") and not fn.startswith("release_notes/"):
                    src_set.update(ow)
            owners = sorted(src_set or all_set)
        if not owners:
            owners = list(global_maintainers)
        resolved_owners.append(owners)
        for o in owners:
            owner_mask[o] |= 1 << i
        status = str(pr.get("basic") or pr.get("ci_status") or "pending").lower()
        green_flags.append(status in ("success", "pass", "green"))
        if len(owners) == 1:
            articulation_prs.append({"num": pr["num"], "sole_owner": owners[0], "fallback": list(global_maintainers)})

    k_star, kept_masks, by_mask, opt_sols = exact_min_set_cover(n, owner_mask)
    best_sol = max(opt_sols, key=lambda s: sum(_popcnt(kept_masks[idx]) for idx in s))
    chosen_masks = sorted([kept_masks[idx] for idx in best_sol], key=lambda m: -_popcnt(m))
    l_star, _dinic_assign = min_max_load_dinic(n, chosen_masks)
    mcmf_assign = balanced_green_mcmf(n, chosen_masks, l_star, green_flags)

    withdrawn_by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for wp in withdrawn_entries:
        withdrawn_by_domain[wp["domain_bucket"]].append(wp)

    if group_by == "domain":
        dom_order: list[str] = []
        dom_groups: dict[str, list[int]] = {}
        active_idx = 0
        for pr in prs:
            d_lbl = str(pr.get("domain_bucket") or pr.get("bucket_label") or "General").strip()
            if d_lbl not in dom_groups:
                dom_order.append(d_lbl)
                dom_groups[d_lbl] = []
            if not _is_withdrawn_pr(pr):
                dom_groups[d_lbl].append(active_idx)
                active_idx += 1
        display_groups: list[tuple[str | None, list[int], list[dict[str, Any]]]] = [
            (d_lbl, dom_groups[d_lbl], list(withdrawn_by_domain.get(d_lbl, [])))
            for d_lbl in dom_order
        ]
    else:
        display_groups = [(None, item_idxs, []) for item_idxs in mcmf_assign if item_idxs]

    buckets: list[dict[str, Any]] = []
    for bi, (explicit_label, item_idxs, bucket_withdrawn) in enumerate(display_groups, 1):
        if not item_idxs and not bucket_withdrawn:
            continue
        b_mask = sum(1 << idx for idx in item_idxs)
        cands: list[tuple[int, str, bool, list[int]]] = []
        if b_mask:
            for o, om in owner_mask.items():
                inter = om & b_mask
                if inter:
                    iprs = [int(active_prs[idx]["num"]) for idx in item_idxs if (inter >> idx) & 1]
                    cands.append((len(iprs), o, inter == b_mask, iprs))
        cands.sort(key=lambda x: (-x[0], x[1]))
        route_tokens = [
            f"@{o} all" if is_all else f"@{o} " + " ".join(f"#{p}" for p in iprs)
            for _cnt, o, is_all, iprs in cands
        ]
        bucket_prs = []
        for idx in item_idxs:
            pr = active_prs[idx]
            state_raw = str(pr.get("copy_state") or "").lower()
            if state_raw in ("blocked", "editing", "do_not_copy"):
                icon = "🚫"
            elif green_flags[idx]:
                icon = "✅"
            else:
                icon = "⏳"
            raw_tags = [str(t).strip() for t in (pr.get("tags") or []) if str(t).strip()]
            is_triton_pr = any("triton" in str(fn).lower() for fn in (pr.get("files") or []))
            if is_triton_pr and not any("triton" in t.lower() for t in raw_tags):
                raw_tags.insert(0, "Triton算子")
            bucket_prs.append(
                {
                    "num": int(pr["num"]),
                    "icon": icon,
                    "title": str(pr.get("title", "")),
                    "summary": str(pr.get("summary") or pr.get("title", "")),
                    "tags": raw_tags,
                    "sole_owner": resolved_owners[idx][0] if len(resolved_owners[idx]) == 1 else None,
                }
            )
        candidates_struct = [
            {"committer": o, "is_all": is_all, "pr_nums": iprs, "is_fallback": False}
            for _cnt, o, is_all, iprs in cands
        ]
        art_nums = [p["num"] for p in bucket_prs if p.get("sole_owner")]
        if art_nums:
            existing = {c["committer"] for c in candidates_struct}
            for gm in global_maintainers:
                if gm not in existing:
                    candidates_struct.append(
                        {
                            "committer": gm,
                            "is_all": len(art_nums) == len(bucket_prs),
                            "pr_nums": list(art_nums),
                            "is_fallback": True,
                        }
                    )
        buckets.append(
            {
                "bucket_id": bi,
                "label": explicit_label or (str(active_prs[item_idxs[0]].get("bucket_label") or f"Bucket {bi}") if item_idxs else f"Bucket {bi}"),
                "pr_count": len(bucket_prs),
                "green_count": sum(1 for p in bucket_prs if p["icon"] == "✅"),
                "withdrawn_count": len(bucket_withdrawn),
                "prs": bucket_prs,
                "withdrawn_prs": bucket_withdrawn,
                "candidates": candidates_struct,
                "candidates_line": "；".join(route_tokens),
                "primary_all_peers": [o for _c, o, is_all, _p in cands if is_all],
            }
        )

    return {
        "ok": True,
        "group_by": group_by,
        "total_prs": n,
        "green_prs": sum(b["green_count"] for b in buckets),
        "withdrawn_count": len(withdrawn_entries),
        "withdrawn_prs": withdrawn_entries,
        "optimal_min_buckets_k_star": k_star,
        "optimal_min_max_load_l_star": l_star,
        "articulation_prs": articulation_prs,
        "global_maintainers": list(global_maintainers),
        "buckets": buckets,
    }


def render_committer_routing_markdown(
    plan: dict[str, Any],
    *,
    repo_slug: str = "vllm-project/vllm-ascend",
) -> str:
    """Render de-personalized copy-paste Markdown contact table with 3-state icons."""
    lines = [
        f"# {repo_slug} PR · ACM-ICPC 最优聚合与多候选容错沟通表",
        "",
        "> **复制防呆图例**：`✅` 可直接复制（CI 全绿）｜`⏳` 代码已稳可顺带复制（CI 运行中）｜`🚫` 正在改代码请勿复制。文案彻底去个性化，可直接发给该桶任意候选 Committer。",
        f"> **ACM-ICPC 求解证明**：{plan['total_prs']} 项 PR（{plan['green_prs']} 项 ✅），Exact Bitmask BnB 最小集合覆盖 **$k^* = {plan['optimal_min_buckets_k_star']}$**，二分 Dinic + SPFA MCMF 最优最大单人负载 **$L^* = {plan['optimal_min_max_load_l_star']}$**。",
        "",
    ]
    for b in plan["buckets"]:
        lines.append(f"## Bucket {b['bucket_id']}（{b['pr_count']} 项 · {b['green_count']}/{b['pr_count']} ✅）")
        lines.append("")
        lines.append(
            "> 你好，这边有几个 PR 已 rebase 至最新 `main` 并补齐单测与 release note（标 `✅` 的最新 `ci-basic` 已全绿），烦请方便时帮忙 Review & Approve："
        )
        lines.append("")
        for pr in b["prs"]:
            lines.append(f"- {pr['icon']} https://github.com/{repo_slug}/pull/{pr['num']} ：{pr['summary']}")
        lines.append("")
        lines.append("**可沟通候选人（分人换行）**：")
        for c in b.get("candidates", []):
            scope = "all" if c["is_all"] else " ".join(f"#{p}" for p in c["pr_nums"])
            tag = "（全局 Maintainer 兜底）" if c.get("is_fallback") else ""
            lines.append(f"- @{c['committer']} {scope}{tag}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
