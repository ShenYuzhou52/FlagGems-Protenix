"""Shared CANN compiler paths and cache protocol for FP32 Linear and BMM."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent / "source_gemm"


def gemm_cache(namespace):
    # Keep the existing source-only digest and separate Linear/BMM key spaces.
    digest = hashlib.sha256()
    for file in sorted(_SOURCE.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    root = os.environ.get("FLAGGEMS_CACHE_DIR") or Path.home() / ".cache/flag_gems"
    cache = Path(root).expanduser().resolve() / namespace / digest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    return cache


@contextmanager
def compiled_gemm(cache, key, spec, *, bias=False):
    """Hold the process lock until the caller has loaded the verified object."""
    import fcntl

    work = cache / "-".join(str(int(d)) for d in key)
    work.mkdir(exist_ok=True)
    with (work / "compile.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        metadata = work / "entry.json"
        if not metadata.exists():
            command = [
                sys.executable,
                str(_SOURCE / "source_linear_compile.py"),
                str(work),
                *(str(int(d)) for d in spec),
            ]
            if bias:
                command.append("--bias")
            with (work / "compile.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=log)
        entry = json.loads(metadata.read_text())
        obj = work / entry["file"]
        if hashlib.sha256(obj.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError("Source GEMM object checksum mismatch")
        yield obj, entry
