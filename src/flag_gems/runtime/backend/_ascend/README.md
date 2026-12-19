# Ascend backend

See the [910C guide](../../../../../docs/ascend_910c.md) for the directory map, registration rules and device checks. The [Protenix example](../../../../../examples/protenix_910c/README.md) includes the model patch and eager-mode setup.

- [ops](ops/) contains the standard ATen exports and device-specific kernels. The FP32 BMM and Softmax implementations follow the names used in [the T-Head backend](../_thead/ops/).
- [registration.py](registration.py) selects optional groups for `flag_gems.enable()` and explicit `only_enable()` requests.
- [fused](fused/) composes kernels, including [triangle attention](fused/triangle_attention.py) and [window scheduling](fused/window_loop.py).
- [native](native/) contains the AscendCL loader, C++ and Ascend C sources. Build products live in `native/lib/` or `FLAG_GEMS_ASCEND_LIB_DIR`.
