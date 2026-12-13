"""Opt-in Ascend routes that own multiple ATen entries or require native libraries."""

from importlib import import_module

from .native import native_path

# Keep legacy include names at the boundary. Each entry owns its extra ATen
# names, which must not be registered a second time by the generic registrar.
_GROUPS = (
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


def register_selected(lib, include, record):
    """Install backend groups and return unconsumed names for only_enable."""
    remaining = list(include)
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
        import_module(f".ops.{module}", __package__).install(lib)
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
        )
        remaining.remove(selector)
    if "protenix_foreach_norm" in remaining:
        from .ops.foreach_norm import install as install_norm

        install_norm(lib, record)
        remaining = [name for name in remaining if name != "protenix_foreach_norm"]
    if updates:
        from .ops.foreach_updates import install as install_updates

        remaining = install_updates(lib, remaining, record)
    return remaining
