# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Numerical Ruler fast precision-drift verifier (zero-NPU)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from infer_rsi.verify import evaluate_numerical_ruler
from infer_rsi.verify.numerical_ruler import _compare_layer, _percentile


def _write_json(path: Path, obj: dict) -> str:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


class TestNumericalRuler(unittest.TestCase):
    def test_identical_vectors_pass(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            v = {"layer.0": [0.1, -0.2, 0.3, 0.4], "layer.1": [1.0, 2.0, 3.0]}
            env = evaluate_numerical_ruler(
                cand_path=_write_json(Path(d) / "c.json", v),
                ref_path=_write_json(Path(d) / "r.json", v),
            )
        self.assertEqual(env.status, "PASS")
        self.assertEqual(env.exit_code.value, 0)
        self.assertEqual(env.data["common"], 2)
        self.assertAlmostEqual(env.data["per_layer"]["layer.0"]["cosine_similarity"], 1.0, places=6)
        self.assertEqual(env.data["per_layer"]["layer.0"]["max_abs_err"], 0.0)

    def test_small_drift_within_threshold_pass(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ref = {"op.a": [1.0, 2.0, 3.0, 4.0]}
            cand = {"op.a": [1.0001, 2.0001, 3.0001, 4.0001]}
            env = evaluate_numerical_ruler(
                cand_path=_write_json(Path(d) / "c.json", cand),
                ref_path=_write_json(Path(d) / "r.json", ref),
                max_abs_err_max=1e-2,
                p99_rel_err_max=1e-2,
            )
        self.assertEqual(env.status, "PASS")
        self.assertGreater(env.data["per_layer"]["op.a"]["cosine_similarity"], 0.999)

    def test_cosine_breach_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ref = {"op.b": [1.0, 0.0, 0.0, 0.0]}
            cand = {"op.b": [0.0, 1.0, 0.0, 0.0]}  # orthogonal -> cos ~ 0
            env = evaluate_numerical_ruler(
                cand_path=_write_json(Path(d) / "c.json", cand),
                ref_path=_write_json(Path(d) / "r.json", ref),
            )
        self.assertEqual(env.status, "FAIL")
        self.assertEqual(env.exit_code.value, 2)
        codes = {f.code for f in env.findings if f.severity.value == "error"}
        self.assertIn("VERIFY_NUMRULER_COSINE", codes)
        self.assertIn("VERIFY_NUMRULER_LAYER_GATE", codes)

    def test_large_abs_err_breach_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ref = {"op.c": [10.0, 10.0]}
            cand = {"op.c": [10.05, 10.05]}
            env = evaluate_numerical_ruler(
                cand_path=_write_json(Path(d) / "c.json", cand),
                ref_path=_write_json(Path(d) / "r.json", ref),
                max_abs_err_max=1e-3,
            )
        self.assertEqual(env.status, "FAIL")
        codes = {f.code for f in env.findings if f.severity.value == "error"}
        self.assertIn("VERIFY_NUMRULER_MAX_ABS", codes)

    def test_nan_inf_fails_unless_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ref = {"op.d": [1.0, 2.0, 3.0]}
            cand = {"op.d": [1.0, float("nan"), 3.0]}
            cp = _write_json(Path(d) / "c.json", cand)
            rp = _write_json(Path(d) / "r.json", ref)
            env_fail = evaluate_numerical_ruler(cand_path=cp, ref_path=rp)
            env_ok = evaluate_numerical_ruler(cand_path=cp, ref_path=rp, allow_nan_inf=True)
        self.assertEqual(env_fail.status, "FAIL")
        self.assertEqual(env_ok.data["per_layer"]["op.d"]["nan_inf"], 1)
        # per-layer finite check still counts even when allowed; not an ERROR when allowed
        finite = [f for f in env_ok.findings if f.code == "VERIFY_NUMRULER_FINITE"][0]
        self.assertEqual(finite.severity.value, "ok")

    def test_no_overlap_warns(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cand = {"op.x": [1.0, 2.0]}
            ref = {"op.y": [1.0, 2.0]}
            env = evaluate_numerical_ruler(
                cand_path=_write_json(Path(d) / "c.json", cand),
                ref_path=_write_json(Path(d) / "r.json", ref),
            )
        self.assertEqual(env.status, "WARN")
        codes = {f.code for f in env.findings}
        self.assertIn("VERIFY_NUMRULER_NO_OVERLAP", codes)

    def test_jsonl_input_format(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text(
                "\n".join(json.dumps({"name": n, "values": v}) for n, v in
                          {"op.a": [1.0, 2.0], "op.b": [3.0, 4.0]}.items()),
                encoding="utf-8",
            )
            env = evaluate_numerical_ruler(
                cand_path=str(p),
                ref_path=_write_json(Path(d) / "r.json", {"op.a": [1.0, 2.0], "op.b": [3.0, 4.0]}),
            )
        self.assertEqual(env.status, "PASS")
        self.assertEqual(env.data["common"], 2)

    def test_len_mismatch_breaches_layer(self) -> None:
        m = _compare_layer([1.0, 2.0], [1.0, 2.0, 3.0])
        self.assertTrue(m["ok"])
        self.assertTrue(m["len_mismatch"])

    def test_percentile_helper(self) -> None:
        self.assertEqual(_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.99), 5.0)
        self.assertEqual(_percentile([], 0.99), 0.0)
        self.assertEqual(_percentile([7.0], 0.5), 7.0)


if __name__ == "__main__":
    unittest.main()
