# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-Green tests verifying PHILOSOPHY.md §8 is mechanically enforced by docs_sync."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from devtools.docs_sync import (
    check_docs_pipeline,
    check_philosophy_and_references,
)
from infer_rsi.core.paths import resolve_repo_root


class TestPhilosophyLinkage(unittest.TestCase):
    def test_live_repo_passes_philosophy_and_docs_sync(self) -> None:
        rep = check_docs_pipeline(resolve_repo_root())
        self.assertTrue(rep["ok"], msg=f"Unexpected docs_sync drift: {rep['issues']}")
        self.assertEqual(rep["verdict"], "DOCS_SYNC_OK")

    def test_blocks_internal_meta_talk_leak_in_customer_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dg = Path(td)
            (dg / "references").mkdir()
            (dg / "references" / "pillar.md").write_text("# Pillar\n", encoding="utf-8")
            (dg / "inference_cloud_for_customers.md").write_text(
                "# For 客户\n本文带有销售基因，区分面子与里子。\n"
                "## 四层矩阵\n[Pillar](references/pillar.md)\n"
                "[看板](qwen4/qwen4_inferencex_standalone.html)\n",
                encoding="utf-8",
            )
            issues = check_philosophy_and_references(dg)
            checks = {i["check"] for i in issues}
            self.assertIn("CUSTOMER_INTERNAL_META_LEAK", checks)

    def test_blocks_dmtp_heading_and_missing_matrix_in_customer_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dg = Path(td)
            (dg / "references").mkdir()
            (dg / "inference_cloud_for_customers.md").write_text(
                "# For 客户\n## 3.4 前沿投机 dmtp-cf 正文\n",
                encoding="utf-8",
            )
            issues = check_philosophy_and_references(dg)
            checks = {i["check"] for i in issues}
            self.assertIn("CUSTOMER_INTERNAL_META_LEAK", checks)
            self.assertIn("CUSTOMER_MISSING_MATRIX_OR_DASHBOARD", checks)

    def test_blocks_broken_and_orphan_references(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dg = Path(td)
            refs = dg / "references"
            refs.mkdir()
            (refs / "orphan_blog.md").write_text("# Orphan\n", encoding="utf-8")
            (dg / "inference_cloud_for_customers.md").write_text(
                "# For 客户\n## 四层矩阵\n[Missing](references/missing_blog.md)\n"
                "[看板](qwen4/qwen4_inferencex_standalone.html)\n",
                encoding="utf-8",
            )
            issues = check_philosophy_and_references(dg)
            checks = {i["check"] for i in issues}
            self.assertIn("BROKEN_REFERENCE_LINK", checks)
            self.assertIn("ORPHAN_REFERENCE_DOC", checks)


if __name__ == "__main__":
    unittest.main()
