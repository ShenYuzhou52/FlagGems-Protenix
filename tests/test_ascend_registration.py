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

    def default_device(self, *, triangle=True, mode=None):
        fake = ModuleType("torch")
        fake.npu = Mock()
        fake.npu.get_device_name.return_value = "Ascend910_9382"
        fake.ops = ModuleType("ops")
        fake.ops.protenix_triangle = ModuleType("protenix_triangle")
        if triangle:
            fake.ops.protenix_triangle.attention = object()
        sys.modules["torch"] = fake
        sys.modules["protenix"] = ModuleType("protenix")
        os.environ.pop("PROTENIX_COMMON_EAGER", None)
        os.environ.pop("FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE", None)
        if mode is not None:
            os.environ["FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE"] = mode
        for _, _, _, files in self.router._GROUPS:
            self.artifacts(*files)
        self.artifacts("libtriangle_general.so", "train_foreach_dispatch.so")
        return fake

    def test_default_device_and_application_scope(self):
        fake = self.default_device()
        fake.npu.get_device_name.return_value = "Ascend910B"
        self.assertIsNone(self.router.protenix_defaults([]))
        fake.npu.get_device_name.return_value = "Ascend910_9382"
        del sys.modules["protenix"]
        self.assertIsNone(self.router.protenix_defaults([]))

    def test_plain_enable_defaults_without_operator_list(self):
        self.default_device()
        names = self.router.protenix_defaults(None)
        self.assertIn("protenix_triangle_packed_qkv", names)
        self.assertIn("protenix_batched_updates", names)
        self.assertIn("ascend_unit_sdpa", names)
        self.assertIn("ascend_train_product", names)
        self.assertEqual(len(names), len(set(names)))

    def test_inference_registration_owns_each_overload_once(self):
        self.default_device(mode="1")
        calls = [self.fake("ops." + x[1]) for x in self.router._GROUPS]
        triangle = self.fake("fused.triangle_attention")
        scatter = self.fake("ops.scatter_dispatch")
        names = self.router.protenix_defaults([])
        rest = self.router.register_selected(self.lib, names, False, automatic=True)
        self.assertEqual(rest, ["mm", "mean"])
        for call in calls:
            call.assert_called_once_with(self.lib)
        triangle.assert_called_once_with(
            self.lib, False, use_ascendc=True, pack_inputs=True, auto_bmm=True
        )
        scatter.assert_called_once_with(self.lib, False)

    def test_default_trainer_keeps_linear_vector_and_training_ops(self):
        self.default_device(triangle=False)
        os.environ.pop("PROTENIX_EAGER_INFERENCE_MODE", None)
        trainer = ModuleType("runner.train")
        trainer.AF3Trainer = object()
        sys.modules["runner.train"] = trainer
        training = [
            "unfold_backward",
            "protenix_foreach_norm",
            "protenix_batched_updates",
        ]
        self.assertEqual(
            self.router.protenix_defaults([]),
            [
                "ascend_train_product",
                "protenix40_linear",
                "protenix40_vector",
                *training,
            ],
        )
        self.assertEqual(
            self.router.protenix_defaults(
                ["aten::mul.Tensor", "bmm", "matmul_backward"]
            ),
            training,
        )
        os.environ["FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE"] = "0"
        self.assertEqual(self.router.protenix_defaults([]), training)

    def test_copy_compilation_uses_destination_pitch(self):
        import ctypes
        from contextlib import nullcontext

        triton = ModuleType("triton")
        triton.__version__ = "3.5.0"
        triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        triton.language = ModuleType("triton.language")
        triton.language.constexpr = int
        triton.jit = lambda f=None, **kw: f or (lambda g: g)
        torch = Mock()
        torch.no_grad = nullcontext
        torch.npu.device = nullcontext
        torch.empty_strided.side_effect = lambda size, stride, **kw: tuple(stride)
        self.fake("ops")
        sys.modules["probe_ascend.ops"].__path__ = [str(BACKEND / "ops")]
        with patch.dict(
            sys.modules,
            {"torch": torch, "triton": triton, "triton.language": triton.language},
        ):
            rows = importlib.import_module("probe_ascend.ops.strided_rows")
            calls = []

            def launch(x, y, out, *args, **kw):
                calls.append(out)
                return Mock(
                    function=123,
                    metadata=Mock(
                        mix_mode="aiv",
                        lock_num=0,
                        workspace_size=0,
                        enable_sync_block_lock=False,
                        force_simt_only=False,
                    ),
                )

            from unittest.mock import MagicMock

            rows._strided_rows = MagicMock()
            rows._strided_rows.__getitem__.return_value = launch
            _, compile_row = rows.register(Mock(), 0)
            for pitch in (80, 480, 2048):
                stride = (0, 0, 0, pitch, 1)
                spec = (14, 1, 1, 1, 233, 80, 0, 0, 0, 0, 0, *stride)
                self.assertEqual(compile_row((ctypes.c_int64 * 16)(*spec)), 123)
                self.assertEqual(calls[-1], stride)

    def test_trainer_extensions_only_own_their_requested_ops(self):
        self.default_device(triangle=False)
        self.artifacts("vector_train.so", "train_foreach_dispatch.so")
        os.environ.pop("PROTENIX_EAGER_INFERENCE_MODE", None)
        trainer = ModuleType("runner.train")
        trainer.AF3Trainer = object()
        sys.modules["runner.train"] = trainer
        self.assertIn("protenix_batched_updates", self.router.protenix_defaults([]))
        extra = "ascend_train_extensions"
        self.assertIn(extra, self.router.protenix_defaults([]))
        for op in (
            "aten::mm",
            "native_layer_norm",
            "native_layer_norm_backward",
            "_softmax_backward_data",
            "silu_backward",
            "sum",
            "constant_pad_nd",
            "sigmoid_backward",
            "matmul",
            "mul",
        ):
            self.assertNotIn(extra, self.router.protenix_defaults([op]))
        for op in (
            "_foreach_add",
            "aten::_foreach_sqrt",
            "_foreach_add_",
            "_foreach_div_",
            "_foreach_lerp_",
            "_foreach_addcmul_",
        ):
            self.assertNotIn(
                "protenix_batched_updates", self.router.protenix_defaults([op])
            )
        product = self.fake("ops.train_product")
        vector = self.fake("ops.locality_vector")
        self.assertEqual(
            [],
            self.router.register_selected(
                self.lib,
                [extra, "ascend_train_product", "protenix40_vector", "mm"],
                False,
                automatic=True,
            ),
        )
        product.assert_called_once_with(self.lib, training=True)
        vector.assert_called_once_with(self.lib, training=True)
        with self.assertRaises(ValueError):
            self.router.register_selected(self.lib, [extra], False)

    def test_train_product_is_optional_and_respects_exclusions(self):
        self.default_device(triangle=False)
        os.environ.pop("PROTENIX_EAGER_INFERENCE_MODE", None)
        trainer = ModuleType("runner.train")
        trainer.AF3Trainer = object()
        sys.modules["runner.train"] = trainer
        for op in ("aten::matmul", "matmul_backward"):
            self.assertNotIn(
                "ascend_train_product", self.router.protenix_defaults([op])
            )
        (Path(self.temp.name) / "train_product.so").unlink()
        self.assertNotIn("ascend_train_product", self.router.protenix_defaults([]))
        self.assertIn("protenix40_linear", self.router.protenix_defaults([]))

    def test_trainer_does_not_narrow_inference_worker(self):
        torch = self.default_device()
        trainer = ModuleType("runner.train")
        trainer.AF3Trainer = object()
        sys.modules["runner.train"] = trainer
        self.assertIn("protenix_triangle_packed_qkv", self.router.protenix_defaults([]))
        del torch.ops.protenix_triangle.attention
        os.environ["PROTENIX_EAGER_INFERENCE_MODE"] = "1"
        self.assertIn("protenix40_linear", self.router.protenix_defaults([]))

    def test_training_defaults(self):
        self.default_device(mode="0")
        self.assertEqual(
            self.router.protenix_defaults([]),
            ["unfold_backward", "protenix_foreach_norm", "protenix_batched_updates"],
        )

    def test_default_exclusions_block_group_and_dependents(self):
        self.default_device()
        blocked = [
            "mm",
            "aten::matmul",
            "aten::add.Tensor",
            "index.Tensor",
            "_safe_softmax",
            "bmm",
            "_foreach_mul_.Tensor",
            "scatter_add_",
        ]
        self.assertEqual(
            self.router.protenix_defaults(blocked),
            [
                "mean",
                "protenix_ppu_row_norm",
                "unfold_backward",
                "protenix_foreach_norm",
            ],
        )

    def test_default_missing_triangle_schema(self):
        self.default_device(triangle=False, mode="1")
        names = self.router.protenix_defaults([])
        self.assertNotIn("protenix_triangle_packed_qkv", names)
        self.assertIn("ascend_shared_rows", names)

    def test_default_missing_binary_does_not_install_dependents(self):
        self.default_device(mode="1")
        for name in ("general_softmax_host.so", "general_bmm_queue.so"):
            (Path(self.temp.name) / name).unlink()
        with self.assertLogs(self.router.__name__, level="WARNING"):
            names = self.router.protenix_defaults([])
        self.assertNotIn("ascend_unit_sdpa", names)
        self.assertNotIn("protenix_denoiser_softmax", names)
        self.assertNotIn("protenix_triangle_packed_qkv", names)
        self.assertNotIn("protenix40_linear", names)
        self.assertIn("protenix40_vector", names)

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
