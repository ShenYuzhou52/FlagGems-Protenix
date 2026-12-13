"""Resolve Ascend binaries only when their corresponding route is requested."""

import os
from pathlib import Path


def native_path(name):
    root = os.environ.get("FLAG_GEMS_ASCEND_LIB_DIR")
    directory = (
        Path(root).expanduser().resolve() if root else Path(__file__).parent / "lib"
    )
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Ascend artifact {path}. Run tools/stage_ascend.py or set "
            "FLAG_GEMS_ASCEND_LIB_DIR to the matching device library directory."
        )
    return path
