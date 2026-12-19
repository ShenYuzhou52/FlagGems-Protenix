"""Build optional 910C FP32 dispatchers against the local PyTorch and CANN ABI."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu
from torch.utils.cpp_extension import include_paths, library_paths


def build(*, training=False):
    native = (
        Path(__file__).resolve().parents[1]
        / "src/flag_gems/runtime/backend/_ascend/native"
    )
    out = Path(os.getenv("FLAG_GEMS_ASCEND_LIB_DIR", native / "lib")).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    npu = Path(torch_npu.__file__).parent
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    inc = [
        *include_paths(),
        npu / "include",
        cann / "include",
        npu / "include/third_party/acl/inc",
        npu / "include/third_party/hccl/inc",
    ]
    libs = [*library_paths(), npu / "lib", cann / "lib64"]
    sources = {
        "train_product": "train_product.cpp",
        "vector_train": "locality_vector_pressure_sampled.cpp",
    }
    if training:
        sources.update(
            general_bmm_queue="general_bmm_queue.cpp",
            linear_dispatch="source_linear_host.cpp",
            train_foreach_dispatch="train_foreach_dispatch.cpp",
        )
        kernels = ("prefetch_vector", "locality_vector")
    else:
        sources["window_loop"] = "window_loop.cpp"
        kernels = ("prefetch_vector", "triangle_pipe", "triangle_pipe_wide")
    with TemporaryDirectory(dir=out) as temp:
        # Optional AIV variant uses the 910C vector ABI. Keep the old object
        # in place for broadcasts, large tensors and unsupported operations.
        inc_dir = cann / "compiler/tikcpp/tikcfw"
        binaries = []
        for stem in kernels:
            print(f"Building {stem}.o", flush=True)
            obj = Path(temp) / (stem + ".tmp.o")
            binary = Path(temp) / (stem + ".o")
            subprocess.run(
                [
                    "ccec",
                    "-c",
                    "-O3",
                    "-std=c++17",
                    "-xcce",
                    "--cce-aicore-lang",
                    "--cce-aicore-arch=dav-c220-vec",
                    "--cce-aicore-only",
                    "-DASCENDC_DUMP=0",
                    *[
                        f"-I{p}"
                        for p in (
                            cann / "include",
                            inc_dir,
                            inc_dir / "impl",
                            inc_dir / "interface",
                            cann / "include/ascendc",
                            cann / "include/ascendc/include",
                        )
                    ],
                    *(["-DGEMS_WIDE_QK"] if stem == "triangle_pipe_wide" else []),
                    str(native / (stem.removesuffix("_wide") + ".cpp")),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            subprocess.run(
                [
                    str(cann / "bin/ld.lld"),
                    "-m",
                    "aicorelinux",
                    "-Ttext=0",
                    str(obj),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            binaries.append(binary)
        for name, file in sources.items():
            print(f"Building {name}.so", flush=True)
            target = Path(temp) / (name + ".so")
            subprocess.run(
                [
                    os.environ.get("CXX", "g++"),
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-D_GLIBCXX_USE_CXX11_ABI="
                    + str(int(torch.compiled_with_cxx11_abi())),
                    *[f"-I{s}" for s in inc],
                    str(native / file),
                    *[f"-L{s}" for s in libs],
                    "-ltorch_cpu",
                    "-ltorch",
                    "-lc10",
                    "-ltorch_npu",
                    "-lascendcl",
                    "-ldl",
                    "-o",
                    str(target),
                ],
                check=True,
            )
        for binary in binaries:
            binary.replace(out / binary.name)
        for name in sources:
            target = Path(temp) / (name + ".so")
            target.replace(out / target.name)
        # The current vector library exports both the original and training
        # entry points. Keep an existing v20 fallback intact on mixed installs.
        if training and not (out / "locality_vector_host.so").exists():
            (out / "locality_vector_host.so").symlink_to("vector_train.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training",
        action="store_true",
        help="Build all 910C training dependencies from source without the v20 archive.",
    )
    build(**vars(parser.parse_args()))
