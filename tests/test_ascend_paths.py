"""Check the 910C checkout and compiler paths without importing the NPU runtime."""

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "src/flag_gems/runtime/backend/_ascend"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAscendPaths(unittest.TestCase):
    def test_build_stage_and_runtime_agree(self):
        tools = load(ROOT / "tools/ascend/__init__.py")
        native = load(BACKEND / "native/__init__.py")
        self.assertEqual(tools.NATIVE, BACKEND / "native")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            artifact = root / "dispatch.so"
            artifact.touch()
            with patch.dict(os.environ, {"FLAG_GEMS_ASCEND_LIB_DIR": str(root)}):
                self.assertEqual(tools.library_dir(), root)
                self.assertEqual(native.native_path(artifact.name), artifact)
            with patch.dict(os.environ, {"FLAG_GEMS_ASCEND_LIB_DIR": ""}):
                self.assertEqual(tools.library_dir(), tools.NATIVE / "lib")
                with self.assertRaises(FileNotFoundError) as error:
                    native.native_path("missing.so")
                self.assertIn(
                    str(tools.library_dir() / "missing.so"), str(error.exception)
                )

    def test_gemm_cache_compile_reuse_and_integrity(self):
        gemm = load(BACKEND / "ops/gemm_utils.py")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"FLAGGEMS_CACHE_DIR": tmp}),
            patch.dict(sys.modules, {"fcntl": Mock()}),
        ):
            digest = hashlib.sha256()
            source = BACKEND / "ops/source_gemm"
            for file in sorted(source.glob("*.py")):
                digest.update(file.name.encode())
                digest.update(file.read_bytes())
            for namespace, key, spec, bias in (
                ("source-linear", (31, 64, 32, 1), (1, 31, 64, 32, 0, 1), True),
                (
                    "source-bmm",
                    (3, 31, 64, 32, False, True),
                    (3, 31, 64, 32, 0, 1),
                    False,
                ),
            ):
                cache = gemm.gemm_cache(namespace)
                expected = Path(tmp).resolve() / namespace / digest.hexdigest()[:20]
                self.assertEqual(cache, expected)
                work = cache / "-".join(str(int(d)) for d in key)
                obj = work / "test.o"

                def compile_object(cmd, **kwargs):
                    self.assertEqual(Path(cmd[1]), source / "source_linear_compile.py")
                    self.assertEqual(Path(cmd[2]), work)
                    self.assertEqual(cmd[3:9], list(map(str, spec)))
                    self.assertEqual(cmd[9:], ["--bias"] if bias else [])
                    obj.write_bytes(b"kernel")
                    entry = dict(
                        file=obj.name, sha256=hashlib.sha256(b"kernel").hexdigest()
                    )
                    (work / "entry.json").write_text(json.dumps(entry))

                with patch.object(
                    gemm.subprocess, "run", side_effect=compile_object
                ) as run:
                    for _ in range(2):
                        with gemm.compiled_gemm(cache, key, spec, bias=bias) as (
                            path,
                            entry,
                        ):
                            self.assertEqual(path, obj)
                            self.assertEqual(entry["file"], obj.name)
                    obj.write_bytes(b"corrupt")
                    with self.assertRaisesRegex(RuntimeError, "checksum"):
                        with gemm.compiled_gemm(cache, key, spec, bias=bias):
                            self.fail("Unverified object reached the loader")
                    run.assert_called_once()

    def test_guide_commands_and_model_imports_exist(self):
        guide = (ROOT / "docs/ascend_910c.md").read_text(encoding="utf-8")
        for command in re.findall(r"python (tools/[\w/]+\.py)", guide):
            self.assertTrue((ROOT / command).is_file(), command)
        model = ROOT / "examples/protenix_910c/protenix-v2.0.0.patch"
        pattern = r"^\+\s*from flag_gems\.runtime\.backend\._ascend\.([\w.]+) import "
        imports = re.findall(pattern, model.read_text(encoding="utf-8"), re.MULTILINE)
        self.assertIn("fused.protenix_pair_masks", imports)
        for name in imports:
            self.assertTrue(
                (BACKEND / (name.replace(".", "/") + ".py")).is_file(), name
            )


if __name__ == "__main__":
    unittest.main()
