# Protenix v2.0.0 on Ascend 910C

[Backend guide](../../docs/ascend_910c.md) · [Protenix base revision](https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d)

The companion patch contains the model, runner, build helpers and tests used with this backend. Apply it once to a clean Protenix checkout at the revision above. The patch excludes the local deployment notes. The example omits two retired opt-in gate experiments whose kernels are absent from this backend. The standard eager paths are unchanged.

## Checkout layout

```text
workspace/
├── FlagGems-910C/     # This repository, branch protenix
└── Protenix/          # Model sources at the pinned revision
```

Use `git clone -b protenix https://github.com/ShenYuzhou52/FlagGems-Protenix.git FlagGems-910C` for the layout above. Both root variables below accept other directory names. Supply absolute checkout roots, without a trailing `src`. The [backend path comparison](../../docs/ascend_910c.md) lists the corresponding T-Head and Ascend modules.

## Apply and verify

Start at the root of this FlagGems checkout with a clean Protenix v2.0.0 checkout in the adjacent directory. Use Bash in an environment with the Protenix dependencies, CANN 9.0.0, Ascend Triton and matching PyTorch and torch_npu 2.10 builds.

```bash
set -e
export PROTENIX_FLAGGEMS_ROOT="$PWD"
export PROTENIX_MODEL_ROOT="$(cd ../Protenix && pwd)"
patch="$PWD/examples/protenix_910c/protenix-v2.0.0.patch"
(
  cd "$PROTENIX_MODEL_ROOT"
  test "$(git rev-parse HEAD)" = 2475421477ab414b571149ad4a875c390ff8a35d
  test -z "$(git status --porcelain)"
  git apply --check "$patch"
  git apply --index "$patch"
  test "$(git write-tree)" = 401c4e97934117cced38843021633c03ff3fdbc2
  python -m unittest discover -s tests -p test_flagos_training.py
)
```

## Build and train

Use a worker with one allocated NPU visible. Set the usual Protenix data and checkpoint paths and pass your normal training arguments to the runner.

```bash
export BASE_DEVICE=npu PROTENIX_COMMON_EAGER=1
source "$PROTENIX_FLAGGEMS_ROOT/examples/protenix_910c/source_stack.sh"
export TASK_QUEUE_ENABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_COMPILE_DISABLE=1 PROTENIX_CUDA_GRAPH=0 PROTENIX_ASCEND_DENOISE_GRAPH=0
unset PROTENIX_FLAGGEMS FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE
unset PROTENIX_EAGER_INFERENCE_MODE PROTENIX_TRIANGLE_TWO_BIAS
cd "$PROTENIX_FLAGGEMS_ROOT"
python tools/build_ascend_products.py --training
cd "$PROTENIX_MODEL_ROOT"
python -m runner.flagos train "$@"
```

The source-mode 910C training entry calls `flag_gems.enable()` once per worker. The expected INFO messages include `Ascend 910C enable routes` and `FlagGems operator selection: all`. Explicit operator lists are still supported. Check device traces to measure actual coverage. The first training step in an empty cache can take many minutes while CANN builds shape-specific kernels. Use separate caches for incompatible software stacks.

The training build does not install all inference artifacts. See the backend guide for the inference setup. The environment script resolves the backend from its own checkout and defaults to the sibling `Protenix` directory. It keeps existing CANN paths after the two checkout paths.

The optional Docker wrapper `run-model-source` requires the existing project image. Set `PROTENIX_PROJECT_ROOT` to the host directory containing `env/image-source-id` and `repos/`. It mounts this directory at `/project`. For the wrapper only, root overrides must be container paths. Its defaults are `/project/repos/FlagGems-910C` and `/project/repos/Protenix`. The one-step `flagos_1ubq.py` smoke test also needs the project's external fixture and RNG helpers. No images, model weights, datasets or build outputs are included here.
