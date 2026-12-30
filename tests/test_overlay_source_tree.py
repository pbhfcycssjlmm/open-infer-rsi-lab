# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-NPU unit tests for `overlay_source_tree` prebuilt asset sync & persistent cache flags."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import infer_rsi.ops as ops_pkg
from infer_rsi.ops.overlay_source_tree import (
    CACHE_ENV_SUBDIRS,
    build_persistent_cache_docker_args,
    discover_prebuilt_assets,
    main,
    sync_prebuilt_assets,
)
from infer_rsi.ops.run_archive import verify_registered_script

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestOverlaySourceTree(unittest.TestCase):
    def test_registry_and_ops_exports(self) -> None:
        meta = verify_registered_script("overlay_source_tree", repo_root=REPO_ROOT)
        self.assertEqual(meta["status"], "active")
        self.assertEqual(meta["path"], "infer_rsi/ops/overlay_source_tree.py")
        self.assertIs(ops_pkg.sync_prebuilt_assets, sync_prebuilt_assets)
        self.assertIs(ops_pkg.build_persistent_cache_docker_args, build_persistent_cache_docker_args)

    def test_dry_run_and_real_sync_preserve_python_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "image_pkg"
            ovl_dir = root / "overlay_pkg"
            (img_dir / "csrc").mkdir(parents=True)
            (ovl_dir / "csrc").mkdir(parents=True)

            # Image package has prebuilt assets + original python files
            (img_dir / "_build_info.py").write_text('BUILD_TAG = "img_prebuilt"\n', encoding="utf-8")
            (img_dir / "csrc" / "_C.cpython-311-aarch64-linux-gnu.so").write_bytes(b"\x7fELFprebuilt_so")
            (img_dir / "worker.py").write_text("IMAGE_OLD_CODE = True\n", encoding="utf-8")

            # Overlay has modified python source that MUST NOT be overwritten
            (ovl_dir / "worker.py").write_text("OVERLAY_PATCHED_CODE = True\n", encoding="utf-8")

            discovered = [p.as_posix() for p in discover_prebuilt_assets(img_dir)]
            self.assertEqual(discovered, ["_build_info.py", "csrc/_C.cpython-311-aarch64-linux-gnu.so"])

            # Dry-run previews without modifying overlay_pkg
            buf_dry = io.StringIO()
            with redirect_stdout(buf_dry):
                rc_dry = main([
                    "--image-pkg-dir", str(img_dir),
                    "--overlay-pkg-dir", str(ovl_dir),
                    "--dry-run", "--json",
                ])
            self.assertEqual(rc_dry, 0)
            dry_payload = json.loads(buf_dry.getvalue())
            self.assertTrue(dry_payload["dry_run"])
            self.assertEqual(dry_payload["asset_sync"]["copied_count"], 2)
            self.assertFalse((ovl_dir / "_build_info.py").exists())
            self.assertFalse((ovl_dir / "csrc" / "_C.cpython-311-aarch64-linux-gnu.so").exists())

            # Real sync copies _build_info.py and csrc/*.so, leaves worker.py untouched
            res = sync_prebuilt_assets(img_dir, ovl_dir, dry_run=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["copied_count"], 2)
            self.assertEqual((ovl_dir / "_build_info.py").read_text(encoding="utf-8"), 'BUILD_TAG = "img_prebuilt"\n')
            self.assertEqual(
                (ovl_dir / "csrc" / "_C.cpython-311-aarch64-linux-gnu.so").read_bytes(),
                b"\x7fELFprebuilt_so",
            )
            self.assertEqual((ovl_dir / "worker.py").read_text(encoding="utf-8"), "OVERLAY_PATCHED_CODE = True\n")

    def test_persistent_cache_docker_flags_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_root = Path(td) / "compile_cache"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--host-cache-root", str(cache_root),
                    "--container-cache-root", "/cache/persist",
                    "--create-cache-dirs",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            cm = payload["cache_mount"]
            for env_key, subdir in CACHE_ENV_SUBDIRS.items():
                expected_c = f"/cache/persist/{subdir}"
                expected_h = cache_root / subdir
                self.assertEqual(cm["env_vars"][env_key], expected_c)
                self.assertTrue(expected_h.is_dir())
                self.assertIn(f"{expected_h}:{expected_c}", cm["docker_args"])
                self.assertIn(f"{env_key}={expected_c}", cm["docker_args"])
            self.assertEqual(len(cm["mounts"]), 4)
            self.assertIn("TORCH_EXTENSIONS_DIR=/cache/persist/torch_extensions", cm["shell_snippet"])
            self.assertIn("TRITON_CACHE_DIR=/cache/persist/triton", cm["shell_snippet"])
            self.assertIn("VLLM_CACHE_ROOT=/cache/persist/vllm", cm["shell_snippet"])
            self.assertIn("ASCEND_CACHE_PATH=/cache/persist/ascend", cm["shell_snippet"])

    def test_preserves_cann_ops_custom_vendor_tree_and_py310_match_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "image_pkg"
            ovl_dir = root / "overlay_pkg"
            vendor_bin = img_dir / "_cann_ops_custom" / "vendors" / "custom_transformer" / "bin"
            vendor_lib = img_dir / "_cann_ops_custom" / "vendors" / "custom_transformer" / "op_api" / "lib"
            vendor_bin.mkdir(parents=True)
            vendor_lib.mkdir(parents=True)
            ovl_dir.mkdir(parents=True)

            (vendor_bin / "set_env.bash").write_text("export ASCEND_CUSTOM_OPP_PATH=/opt/ops\n", encoding="utf-8")
            (vendor_lib / "libcust_opapi.so").write_bytes(b"\x7fELFcust")
            (img_dir / "worker.py").write_text("OLD = 1\n", encoding="utf-8")
            # Overlay contains Python 3.10+ match/case syntax (must NOT false-abort on Python 3.9 host)
            (ovl_dir / "hisparse_pd.py").write_text(
                "def route(x):\n    match x:\n        case 1:\n            return 'a'\n        case _:\n            return 'b'\n",
                encoding="utf-8",
            )
            (ovl_dir / "worker.py").write_text("NEW = 2\n", encoding="utf-8")

            res = sync_prebuilt_assets(img_dir, ovl_dir, dry_run=False, verify_syntax=True)
            self.assertTrue(res["ok"], f"Unexpected syntax/sync failure: {res}")
            self.assertTrue((ovl_dir / "_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash").is_file())
            self.assertTrue((ovl_dir / "_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so").is_file())
            self.assertEqual((ovl_dir / "worker.py").read_text(encoding="utf-8"), "NEW = 2\n")

            # Real syntax error MUST still abort
            (ovl_dir / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            res_bad = sync_prebuilt_assets(img_dir, ovl_dir, dry_run=True, verify_syntax=True)
            self.assertFalse(res_bad["ok"])
            self.assertTrue(res_bad["aborted"])


if __name__ == "__main__":
    unittest.main()
