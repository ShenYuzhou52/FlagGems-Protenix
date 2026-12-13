"""Run directly with Python, including on machines without Triton or an NPU."""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "src/flag_gems/runtime/backend/_ascend"


class TestAscendRegistration(unittest.TestCase):
    def setUp(self):
        # Bypass the hardware probes in the FlagGems package initializer.
        package = ModuleType("probe_ascend")
        package.__path__ = [str(BACKEND)]
        modules = patch.dict(sys.modules, {"probe_ascend": package})
        modules.start()
        self.addCleanup(modules.stop)
        self.router = importlib.import_module("probe_ascend.registration")
        self.lib = object()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {"FLAG_GEMS_ASCEND_LIB_DIR": self.temp.name})
        env.start()
        self.addCleanup(env.stop)

    def fake(self, name):
        module = ModuleType(name)
        module.install = Mock()
        sys.modules["probe_ascend." + name] = module
        return module.install

    def artifacts(self, *names):
        for name in names:
            (Path(self.temp.name) / name).touch()

    def test_ordinary_entries_are_not_intercepted(self):
        names = ("mean", "bmm", "sigmoid", "unfold_backward")
        self.assertEqual(
            self.router.register_selected(self.lib, names, False), list(names)
        )

    def test_groups_consume_aliases_once(self):
        requested = ["mean", "bmm", "sigmoid", "protenix40_vector", "protenix40_linear"]
        before = requested.copy()
        linear = self.fake("ops.source_linear")
        vector = self.fake("ops.locality_vector")
        self.artifacts(
            "linear_dispatch.so",
            "general_bmm_queue.so",
            "locality_vector.o",
            "locality_vector_host.so",
        )
        self.assertEqual(
            self.router.register_selected(self.lib, requested, False), ["mean"]
        )
        linear.assert_called_once_with(self.lib)
        vector.assert_called_once_with(self.lib)
        self.assertEqual(before, requested)

    def test_unit_sdpa_is_opt_in_and_requires_safe_softmax(self):
        install = self.fake("ops.denoise_sdpa")
        softmax = self.fake("ops.safe_softmax")
        names = ["protenix_denoiser_softmax", "scaled_dot_product_attention"]
        self.artifacts("general_softmax_host.so")
        self.assertEqual(
            self.router.register_selected(self.lib, names, False), names[1:]
        )
        install.assert_not_called()
        with self.assertRaisesRegex(ValueError, "requires"):
            self.router.register_selected(self.lib, ["ascend_unit_sdpa"], False)
        names.append("ascend_unit_sdpa")
        with self.assertRaisesRegex(FileNotFoundError, "denoise_sdpa_host.so"):
            self.router.register_selected(self.lib, names, False)
        softmax.assert_called_once_with(self.lib)
        self.artifacts("denoise_sdpa_host.so")
        self.assertEqual(self.router.register_selected(self.lib, names, False), [])
        install.assert_called_once_with(self.lib)

    def test_shared_rows_is_opt_in(self):
        install = self.fake("ops.shared_rows")
        names = ["index", "index.Tensor", "mean"]
        self.assertEqual(self.router.register_selected(self.lib, names, False), names)
        install.assert_not_called()
        self.assertEqual(
            self.router.register_selected(
                self.lib, names + ["ascend_shared_rows"], False
            ),
            ["mean"],
        )
        install.assert_called_once_with(self.lib)

    def test_missing_artifacts_fail_before_registration(self):
        linear = self.fake("ops.source_linear")
        self.artifacts("linear_dispatch.so", "general_bmm_queue.so")
        with self.assertRaisesRegex(FileNotFoundError, "general_norm_host.so"):
            self.router.register_selected(
                self.lib, ["protenix40_linear", "protenix_ppu_row_norm"], False
            )
        linear.assert_not_called()

    def test_group_only_selection(self):
        norm = self.fake("ops.row_norm")
        softmax = self.fake("ops.safe_softmax")
        scatter = self.fake("ops.scatter_dispatch")
        self.artifacts("general_norm_host.so", "general_softmax_host.so")
        names = {"protenix_ppu_row_norm", "protenix_denoiser_softmax", "scatter_add_"}
        self.assertEqual(self.router.register_selected(self.lib, names, True), [])
        norm.assert_called_once_with(self.lib)
        softmax.assert_called_once_with(self.lib)
        scatter.assert_called_once_with(self.lib, True)

    def test_conflicting_backends(self):
        for names in (
            ["protenix_triangle_attention", "protenix_triangle_packed_qkv"],
            ["protenix_batched_updates", "protenix_clip_mul"],
        ):
            with self.assertRaises(ValueError):
                self.router.register_selected(self.lib, names, False)

    def test_triangle_options(self):
        install = self.fake("fused.triangle_attention")
        for name, ascendc, packed in (
            ("protenix_triangle_attention_cann", False, False),
            ("protenix_triangle_attention", True, False),
            ("protenix_triangle_packed_qkv", True, True),
        ):
            if ascendc:
                self.artifacts("libtriangle_general.so")
            self.assertEqual(self.router.register_selected(self.lib, [name], True), [])
            install.assert_called_with(
                self.lib, True, use_ascendc=ascendc, pack_inputs=packed
            )

    def test_training_keeps_generic_entries(self):
        norm = self.fake("ops.foreach_norm")
        updates = self.fake("ops.foreach_updates")
        updates.return_value = ["unfold_backward"]
        names = ["unfold_backward", "protenix_foreach_norm", "protenix_clip_mul"]
        self.assertEqual(
            self.router.register_selected(self.lib, names, True), ["unfold_backward"]
        )
        norm.assert_called_once_with(self.lib, True)
        updates.assert_called_once_with(
            self.lib, ["unfold_backward", "protenix_clip_mul"], True
        )


if __name__ == "__main__":
    unittest.main()
