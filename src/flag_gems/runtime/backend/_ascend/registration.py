"""Default and explicit ATen routes for the Ascend backend."""

import logging
import os
import sys
from importlib import import_module

from .native import native_path

# Keep legacy include names at the boundary. Each entry owns its extra ATen
# names, which must not be registered a second time by the generic registrar.
_GROUPS = (
    (
        "ascend_train_product",
        "train_product",
        (),
        ("train_product.so", "general_bmm_queue.so"),
    ),
    (
        "ascend_unit_sdpa",
        "denoise_sdpa",
        ("scaled_dot_product_attention",),
        ("denoise_sdpa_host.so",),
    ),
    ("ascend_shared_rows", "shared_rows", ("index", "index.Tensor"), ()),
    (
        "protenix40_linear",
        "source_linear",
        ("bmm",),
        ("linear_dispatch.so", "general_bmm_queue.so"),
    ),
    (
        "protenix40_vector",
        "locality_vector",
        ("sigmoid",),
        ("locality_vector.o", "locality_vector_host.so"),
    ),
    ("protenix_ppu_row_norm", "row_norm", (), ("general_norm_host.so",)),
    ("protenix_denoiser_softmax", "safe_softmax", (), ("general_softmax_host.so",)),
)
_TRIANGLE = {
    "protenix_triangle_attention",
    "protenix_triangle_attention_cann",
    "protenix_triangle_packed_qkv",
}
_UPDATES = {"protenix_adam_addcdiv", "protenix_clip_mul", "protenix_batched_updates"}


# These routes install several overloads atomically. If any member is
# excluded, leave the entire group to ATen rather than undo an exclusion.
_OWNERS = {
    "ascend_train_product": {"matmul", "matmul_backward"},
    "ascend_train_extensions": {
        "mm",
        "sigmoid_backward",
        "silu_backward",
        "native_layer_norm_backward",
        "_softmax_backward_data",
        "sum",
        "layer_norm",
        "native_layer_norm",
    },
    "protenix40_linear": {"linear", "bmm"},
    "protenix40_vector": {
        "add",
        "add_",
        "sub",
        "mul",
        "mul_",
        "div",
        "div_",
        "neg",
        "silu",
        "silu_",
        "sigmoid",
        "sigmoid_",
        "constant_pad_nd",
        "copy_",
        "clone",
        "zero_",
        "fill_",
    },
    "protenix_ppu_row_norm": {"layer_norm"},
    "protenix_denoiser_softmax": {"_safe_softmax"},
    "ascend_unit_sdpa": {"scaled_dot_product_attention"},
    "ascend_shared_rows": {"index"},
    "protenix_batched_updates": {
        "_foreach_addcdiv_",
        "_foreach_mul_",
        "_foreach_lerp_",
        "_foreach_add",
        "_foreach_add_",
        "_foreach_sqrt",
        "_foreach_div_",
        "_foreach_addcmul_",
    },
    "protenix_foreach_norm": {"_foreach_norm"},
    "protenix_triangle_packed_qkv": {"protenix_triangle::attention"},
}


def protenix_defaults(exclude):
    """Return None outside Protenix, or the device's supported default routes.

    The model's existing two-bias schema is optional. Never import Protenix
    from the generic registration entry or infer training from GradMode:
    model initialization usually runs with gradients enabled in both modes.
    """
    if "protenix" not in sys.modules and os.getenv("PROTENIX_COMMON_EAGER") != "1":
        return None

    import torch

    if torch.npu.get_device_name(torch.npu.current_device()) != "Ascend910_9382":
        return None

    blocked = {name.removeprefix("aten::").split(".")[0] for name in exclude or ()}
    selected = []

    def add(name, *files):
        if name in blocked or blocked.intersection(_OWNERS.get(name, ())):
            return
        for artifact in files:
            try:
                native_path(artifact)
            except FileNotFoundError:
                logging.getLogger(__name__).warning(
                    "Skipping %s: missing %s; retaining native implementation",
                    name,
                    artifact,
                )
                return
        selected.append(name)

    # Both launchers initialize with gradients enabled. Only narrow the
    # implicit selection for the Protenix trainer, never for an unrelated
    # process that happens to import a module named runner.train.
    mode = os.getenv("FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE")
    trainer = (
        mode is None
        and os.getenv("PROTENIX_EAGER_INFERENCE_MODE") != "1"
        and not hasattr(torch.ops.protenix_triangle, "attention")
        and any(
            hasattr(sys.modules.get(module), "AF3Trainer")
            for module in ("runner.train", "__main__")
        )
    )
    if trainer:
        # Keep the measured vector and linear groups on the training
        # path. Do not install inference reductions or attention here.
        for selector, _, _, artifacts in _GROUPS:
            if selector in (
                "protenix40_linear",
                "protenix40_vector",
                "ascend_train_product",
            ):
                add(selector, *artifacts)
        if {"ascend_train_product", "protenix40_vector"}.issubset(selected):
            add("ascend_train_extensions", "vector_train.so")
    elif mode != "0":
        for op in ("mm", "mean", "scatter_add_"):
            add(op)
        for selector, _, _, artifacts in _GROUPS:
            if selector != "ascend_unit_sdpa":
                add(selector, *artifacts)
        if "protenix_denoiser_softmax" in selected:
            add("ascend_unit_sdpa", "denoise_sdpa_host.so")
        if "protenix40_linear" in selected and hasattr(
            torch.ops.protenix_triangle, "attention"
        ):
            add("protenix_triangle_packed_qkv", "libtriangle_general.so")

    if mode != "1":
        add("unfold_backward")
        add("protenix_foreach_norm")
        add("protenix_batched_updates", "train_foreach_dispatch.so")
    logging.getLogger(__name__).info("Ascend 910C enable routes: %s", selected)
    return selected


def register_selected(lib, include, record, *, automatic=False):
    """Install backend groups and return unconsumed names for only_enable."""
    remaining = list(include)
    extended = "ascend_train_extensions" in remaining
    if extended:
        if not {"ascend_train_product", "protenix40_vector"}.issubset(remaining):
            raise ValueError(
                "Training extensions require both the product and vector groups"
            )
        native_path("vector_train.so")
        remaining = [
            name
            for name in remaining
            if name != "ascend_train_extensions"
            and name not in _OWNERS["ascend_train_extensions"]
        ]
    triangles = [name for name in remaining if name in _TRIANGLE]
    updates = _UPDATES.intersection(remaining)
    if len(triangles) > 1:
        raise ValueError("Select one triangle attention backend")
    if "protenix_batched_updates" in updates and len(updates) > 1:
        raise ValueError(
            "The C++ and Python batch routes register the same ATen operators"
        )

    # Check the entire selection before mutating the dispatcher.
    if "ascend_unit_sdpa" in remaining and "protenix_denoiser_softmax" not in remaining:
        raise ValueError("ascend_unit_sdpa requires protenix_denoiser_softmax")
    groups = [item for item in _GROUPS if item[0] in remaining]
    for _, _, _, artifacts in groups:
        for name in artifacts:
            native_path(name)
    if triangles and triangles[0] != "protenix_triangle_attention_cann":
        native_path("libtriangle_general.so")
    if "protenix_batched_updates" in updates:
        native_path("train_foreach_dispatch.so")

    if "scatter_add_" in remaining:
        from .ops.scatter_dispatch import install as install_scatter

        install_scatter(lib, record)
        remaining = [name for name in remaining if name != "scatter_add_"]
    for selector, module, owned, _ in groups:
        install_group = import_module(f".ops.{module}", __package__).install
        if extended and selector in {"ascend_train_product", "protenix40_vector"}:
            install_group(lib, training=True)
        else:
            install_group(lib)
        remaining = [
            name for name in remaining if name != selector and name not in owned
        ]
    if triangles:
        from .fused.triangle_attention import install

        selector = triangles[0]
        install(
            lib,
            record,
            use_ascendc=selector != "protenix_triangle_attention_cann",
            pack_inputs=selector == "protenix_triangle_packed_qkv",
            **({"auto_bmm": True} if automatic else {}),
        )
        remaining.remove(selector)
    if "protenix_foreach_norm" in remaining:
        from .ops.foreach_norm import install as install_norm

        install_norm(lib, record)
        remaining = [name for name in remaining if name != "protenix_foreach_norm"]
    if updates:
        from .ops.foreach_updates import install as install_updates

        if extended:
            remaining = install_updates(lib, remaining, record, training=True)
        else:
            remaining = install_updates(lib, remaining, record)
    return remaining
