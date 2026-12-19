"""Build the opt-in unit-scale attention dispatcher against the installed NPU ABI."""

import os
import shlex
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __package__:
    from .ascend import NATIVE, library_dir
else:
    from ascend import NATIVE, library_dir


def build():
    import torch_npu  # noqa: F401 - make the NPU runtime available
    from triton.backends.ascend import utils

    # Both Triton kernels use the (float*, float*, int32) launcher ABI.
    stub, marker, _ = (
        (NATIVE / "general_softmax_host.cxx")
        .read_text()
        .partition("// Compiled after the Ascend Triton launch stub")
    )
    if not marker or "void* arg0, void* arg1, int32_t arg2" not in stub:
        raise RuntimeError("Missing or incompatible Triton launcher")
    output = library_dir()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="denoise-sdpa-") as directory:
        source = Path(directory) / "denoise_sdpa_host.cxx"
        source.write_text(stub + (NATIVE / source.name).read_text())
        compiler = Path(directory) / "cxx"
        compiler.write_text(
            "#!/bin/sh\nexec " + shlex.join([utils._get_cxx(), "-O3"]) + ' "$@"\n'
        )
        compiler.chmod(0o755)
        with patch.dict(os.environ, {"CC": str(compiler)}):
            library = utils._build_npu_ext(
                source.stem,
                None,
                str(source),
                kernel_launcher="torch",
                precompile=False,
            )
        shutil.copyfile(library, output / "denoise_sdpa_host.so")


if __name__ == "__main__":
    build()
