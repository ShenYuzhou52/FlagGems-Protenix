"""Repository paths for the standalone Ascend build and staging commands.

Keep the tools usable before FlagGems, Triton and the device libraries are installed.
"""

import os
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "src/flag_gems/runtime/backend/_ascend"
NATIVE = BACKEND / "native"


def library_dir():
    """Match the runtime native_path lookup, including an empty override."""
    override = os.getenv("FLAG_GEMS_ASCEND_LIB_DIR")
    return Path(override).expanduser().resolve() if override else NATIVE / "lib"
