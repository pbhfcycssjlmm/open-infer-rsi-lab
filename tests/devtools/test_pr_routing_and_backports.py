# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests for ACM-ICPC PR routing (`mallm ops pr-route`) and community review back-ports."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from ascend_vllm.devtools.cli import main as cli_main
from ascend_vllm.devtools.ops.pr_routing import (
    build_committer_routing_plan,
    exact_min_set_cover,
    match_codeowners,
    min_max_load_dinic,
    parse_codeowners,
    render_committer_routing_markdown,
)
from ascend_vllm.devtools.ops.pr_routing_html import (
    load_private_directory,
    render_committer_routing_assets,
    render_committer_routing_html,
    strip_markdown_for_im,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestPrRoutingAndBackports(unittest.TestCase):
    def test_exact_bitmask_bnb_beats_greedy_set_cover_trap(self) -> None:
        # Classic 6-element greedy trap:
        #   greedy_bait covers 4 elements {0,1,2,3}, forcing 3 sets total;
        #   opt_a {0,1,4} + opt_b {2,3,5} achieves provable k* = 2.
        masks = {
            "greedy_bait": 0b001111,
            "opt_a": 0b010011,
            "opt_b": 0b101100,
            "tail_4": 0b010000,
            "tail_5": 0b100000,
        }
        k_star, kept, by_mask, sols = exact_min_set_cover(6, masks)
        self.assertEqual(k_star, 2)
        chosen_sets = {frozenset(by_mask[kept[i]][0] for i in s) for s in sols}
        self.assertIn(frozenset({"opt_a", "opt_b"}), chosen_sets)

    def test_dinic_min_max_load_and_cli_markdown_3state_icons(self) -> None:
        # 4 items, 2 buckets that both cover items {1,2}: optimal min-max load L* = 2.
        l_star, assign = min_max_load_dinic(4, [0b0111, 0b1110])
        self.assertEqual(l_star, 2)
        self.assertEqual(sorted(len(b) for b in assign), [2, 2])

        co_text = (
            "/vllm_ascend/ops/ @alice @bob\n"
            "/vllm_ascend/worker/ @alice @carol\n"
            "/vllm_ascend/device/ @dave\n"
        )
        rules = parse_codeowners(co_text)
        self.assertEqual(match_codeowners("vllm_ascend/ops/foo.py", rules), ["alice", "bob"])

        prs = [
            {"num": 101, "title": "Ops fix", "basic": "success", "files": ["vllm_ascend/ops/a.py"]},
            {"num": 102, "title": "Worker opt", "basic": "pending", "files": ["vllm_ascend/worker/b.py"]},
            {"num": 103, "title": "Editing PR", "basic": "failure", "copy_state": "editing", "files": ["vllm_ascend/ops/c.py"]},
            {"num": 104, "title": "Device opt", "basic": "success", "files": ["vllm_ascend/device/d.py"]},
        ]
        plan = build_committer_routing_plan(prs, codeowners_text=co_text)
        self.assertEqual(plan["optimal_min_buckets_k_star"], 2)
        self.assertEqual(plan["optimal_min_max_load_l_star"], 3)
        self.assertEqual([a["num"] for a in plan["articulation_prs"]], [104])

        md = render_committer_routing_markdown(plan)
        self.assertIn("@alice all", md)
        self.assertIn("@bob #101 #103", md)
        self.assertIn("- ✅ https://github.com/vllm-project/vllm-ascend/pull/101", md)
        self.assertIn("- ⏳ https://github.com/vllm-project/vllm-ascend/pull/102", md)
        self.assertIn("- 🚫 https://github.com/vllm-project/vllm-ascend/pull/103", md)

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "prs.json"
            co_file = Path(td) / "CODEOWNERS"
            out_md = Path(td) / "route.md"
            out_html = Path(td) / "route.html"
            inp.write_text(json.dumps(prs), encoding="utf-8")
            co_file.write_text(co_text, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["ops", "pr-route", "--input", str(inp), "--codeowners", str(co_file), "--out", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.exists())
            self.assertIn("@dave all", out_md.read_text(encoding="utf-8"))

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_h = cli_main(
                    ["ops", "pr-route", "--input", str(inp), "--codeowners", str(co_file), "--format", "html", "--out", str(out_html)]
                )
            self.assertEqual(rc_h, 0)
            html_txt = out_html.read_text(encoding="utf-8")
            self.assertIn("refresh-ts", html_txt)
            self.assertIn("buildPlainMessage", html_txt)
            self.assertIn("CST (UTC+8)", html_txt)
            self.assertIn("committer_private_directory.js", html_txt)
            self.assertIn("showToast", html_txt)
            self.assertNotIn('id="drawer"', html_txt)
            self.assertEqual(strip_markdown_for_im("**bold** `code`"), "bold code")

            # Verify local-only private directory loader (synthetic fixture only).
            priv_csv = Path(td) / "demo_dir.csv"
            priv_csv.write_text(
                "姓名,工号,github账号,github邮箱,部门\n"
                "测试甲,DEMO-1001,@Alice,demo@example.invalid,测试部\n",
                encoding="utf-8",
            )
            loaded = load_private_directory(priv_csv)
            self.assertEqual(loaded["alice"], {"name": "测试甲", "emp_id": "DEMO-1001", "department": "测试部"})
            out_priv = Path(td) / "route_priv.html"
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc_p = cli_main(
                    [
                        "ops", "pr-route",
                        "--input", str(inp),
                        "--codeowners", str(co_file),
                        "--format", "html",
                        "--private-directory", str(priv_csv),
                        "--out", str(out_priv),
                    ]
                )
            self.assertEqual(rc_p, 0)
            priv_html = out_priv.read_text(encoding="utf-8")
            self.assertIn("DEMO-1001", priv_html)
            self.assertNotIn("demo@example.invalid", priv_html)

            # Verify split HTML+JS output & valid JS syntax (regression guard against literal CR/LF regex bug).
            out_split_html = Path(td) / "route_split.html"
            buf4 = io.StringIO()
            with contextlib.redirect_stdout(buf4):
                rc_s = cli_main(
                    [
                        "ops", "pr-route",
                        "--input", str(inp),
                        "--codeowners", str(co_file),
                        "--format", "html",
                        "--split-js",
                        "--out", str(out_split_html),
                    ]
                )
            self.assertEqual(rc_s, 0)
            out_split_js = out_split_html.with_suffix(".js")
            self.assertTrue(out_split_js.exists())
            split_html = out_split_html.read_text(encoding="utf-8")
            split_js = out_split_js.read_text(encoding="utf-8")
            self.assertIn('<script src="./committer_private_directory.js"', split_html)
            self.assertIn('<script src="./route_split.js"></script>', split_html)
            self.assertLess(
                split_html.index("committer_private_directory.js"),
                split_html.index("route_split.js"),
            )
            self.assertNotIn("const DATA =", split_html)
            self.assertIn(".pill.hl{", split_html)
            self.assertIn("function selectPR(", split_js)
            self.assertIn("function wirePRRows(", split_js)
            self.assertIn("btn.dataset.prs", split_js)
            self.assertIn(r"txt.split(/\r?\n/)", split_js)
            self.assertIn(r"'\t'", split_js)
            self.assertNotIn("\r", split_js)
            if shutil.which("node"):
                chk = subprocess.run(["node", "--check", str(out_split_js)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, chk.stderr)
                # Also syntax-check inline script extracted from single-file HTML.
                m = re.search(r"<script>\n([\s\S]*?)</script>", html_txt)
                self.assertIsNotNone(m)
                inline_js = Path(td) / "inline_check.js"
                inline_js.write_text(m.group(1), encoding="utf-8")
                chk_in = subprocess.run(["node", "--check", str(inline_js)], capture_output=True, text=True)
                self.assertEqual(chk_in.returncode, 0, chk_in.stderr)

    def test_community_review_backports_in_qwen4_lossless_pack(self) -> None:
        pack = REPO_ROOT / "tools" / "mm_bench" / "qwen4_lossless_pack"
        if not pack.is_dir():
            self.skipTest("Model-specific Qwen4 patch pack is decoupled into vllm-ascend branch")
        o27f = (pack / "apply_o27f.py").read_text(encoding="utf-8")
        self.assertIn("len(chunk_indices) // 2", o27f)

        o28 = (pack / "apply_o28.py").read_text(encoding="utf-8")
        self.assertEqual(o28.count("@triton.jit("), 3)
        self.assertEqual(o28.count("do_not_specialize="), 3)

        o29a = (pack / "apply_o29a.py").read_text(encoding="utf-8")
        self.assertEqual(o29a.count("@triton.jit("), 2)
        self.assertEqual(o29a.count("do_not_specialize="), 2)
        self.assertIn("_o29_rows <= 128", o29a)
        self.assertIn('getattr(self.layer.expert_gate, "tp_size", 1) == 1', o29a)

        lifecycle = json.loads((pack / "PATCH_LIFECYCLE.json").read_text(encoding="utf-8"))
        self.assertEqual(lifecycle["patches"]["apply_o31.py"]["upstream_pr"], "vllm-project/vllm-ascend#26666")
        self.assertNotEqual(lifecycle["patches"]["apply_o28.py"]["upstream_pr"], "vllm-project/vllm-ascend#26961")

    def test_domain_grouping_preserves_global_k_star_and_cross_domain_reviewers(self) -> None:
        prs = [
            {"num": 1, "title": "t1", "basic": "success", "src_owners": ["alice", "bob"], "domain_bucket": "Attention 架构 (attn arch)"},
            {"num": 2, "title": "t2", "basic": "success", "src_owners": ["alice"], "domain_bucket": "投机解码 (spec decode)"},
            {"num": 3, "title": "t3", "basic": "success", "src_owners": ["carol"], "domain_bucket": "投机解码 (spec decode)"},
        ]
        plan = build_committer_routing_plan(prs, group_by="domain")
        self.assertEqual(plan["group_by"], "domain")
        self.assertEqual(plan["optimal_min_buckets_k_star"], 2)
        self.assertEqual([b["label"] for b in plan["buckets"]], ["Attention 架构 (attn arch)", "投机解码 (spec decode)"])
        self.assertEqual([p["num"] for p in plan["buckets"][1]["prs"]], [2, 3])
        # alice appears across both domains with scoped PR subsets
        b1_alice = next(c for c in plan["buckets"][0]["candidates"] if c["committer"] == "alice")
        b2_alice = next(c for c in plan["buckets"][1]["candidates"] if c["committer"] == "alice")
        self.assertTrue(b1_alice["is_all"])
        self.assertEqual(b2_alice["pr_nums"], [2])

    def test_triton_operator_auto_tag_and_html_badge(self) -> None:
        prs = [
            {
                "num": 27242,
                "title": "Fix Mamba Triton kernel",
                "basic": "success",
                "copy_state": "editing",
                "files": ["vllm_ascend/ops/triton/mamba/precopy.py"],
                "src_owners": ["ShyRa1n"],
                "domain_bucket": "算子与权重 NZ (ops / weight nz)",
            },
            {
                "num": 26755,
                "title": "GDN prefill",
                "basic": "success",
                "tags": ["已Approve·求ready-precise"],
                "files": ["vllm_ascend/device/device_op.py"],
                "src_owners": ["QwertyJack"],
                "domain_bucket": "算子与权重 NZ (ops / weight nz)",
            },
        ]
        plan = build_committer_routing_plan(prs, group_by="domain")
        p_triton = next(p for p in plan["buckets"][0]["prs"] if p["num"] == 27242)
        self.assertIn("Triton算子", p_triton["tags"])
        self.assertEqual(p_triton["icon"], "🚫")
        self.assertEqual(plan["green_prs"], 1)
        html, app_js = render_committer_routing_assets(plan)
        self.assertIn("triton-cutout-t", html)
        self.assertIn("triton-cutout-t", app_js)
        self.assertIn("freyfwt", app_js)
        self.assertIn("📋", app_js)
        self.assertIn("已Approve·求ready-precise", app_js)

    def test_withdrawn_legacy_prs_excluded_from_screening_and_rendered_gray(self) -> None:
        prs = [
            {"num": 27248, "title": "npugraph_ex freeze", "state": "closed", "copy_state": "withdrawn", "basic": "success",
             "src_owners": ["pisceskkk"], "domain_bucket": "图编译与静态核 (graph)", "close_reason": "npugraph_ex 季度下线"},
            {"num": 27095, "title": "FIA graph task", "state": "closed", "copy_state": "withdrawn", "basic": "success",
             "src_owners": ["yiz-liu"], "domain_bucket": "图编译与静态核 (graph)", "close_reason": "FIA 季度下线"},
            {"num": 27232, "title": "MRV2 KVConnector", "state": "open", "basic": "success",
             "src_owners": ["yzeyu71"], "domain_bucket": "KV 缓存与 PD 分离 (KVCache / KVConnector / router)"},
            {"num": 27261, "title": "KV rebase static kernel", "state": "closed", "copy_state": "withdrawn", "basic": "success",
             "src_owners": ["Angazenn"], "domain_bucket": "KV 缓存与 PD 分离 (KVCache / KVConnector / router)"},
        ]
        plan = build_committer_routing_plan(prs, group_by="domain")
        self.assertEqual(plan["total_prs"], 1)
        self.assertEqual(plan["green_prs"], 1)
        self.assertEqual(plan["withdrawn_count"], 3)
        self.assertEqual([w["num"] for w in plan["withdrawn_prs"]], [27248, 27095, 27261])
        b_graph = plan["buckets"][0]
        self.assertEqual(b_graph["pr_count"], 0)
        self.assertEqual(b_graph["candidates"], [])
        self.assertEqual([w["num"] for w in b_graph["withdrawn_prs"]], [27248, 27095])
        b_kv = plan["buckets"][1]
        self.assertEqual([p["num"] for p in b_kv["prs"]], [27232])
        self.assertNotIn("Angazenn", [c["committer"] for c in b_kv["candidates"]])
        html, app_js = render_committer_routing_assets(plan)
        self.assertIn(".pill.withdrawn{", html)
        self.assertIn(".pr-row.withdrawn{", html)
        self.assertIn("appendWithdrawnSection", app_js)
        self.assertIn(".pr-row:not(.withdrawn)", app_js)
        if shutil.which("node"):
            with tempfile.TemporaryDirectory() as td:
                jp = Path(td) / "w.js"
                jp.write_text(app_js, encoding="utf-8")
                chk = subprocess.run(["node", "--check", str(jp)], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, chk.stderr)


if __name__ == "__main__":
    unittest.main()
