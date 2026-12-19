"""Verify and stage the archived Ascend libraries for source/editable installs."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

if __package__:
    from .ascend import NATIVE, library_dir
else:
    from ascend import NATIVE, library_dir

TRAIN = "train_foreach_dispatch.so"


def stage(runtime, training, destination):
    manifest = json.loads((NATIVE / "v20.sha256.json").read_text(encoding="utf-8"))
    pending = {}
    for name, expected in manifest.items():
        if name == TRAIN:
            if training is None:
                continue
            if training.suffix == ".so":
                data = training.read_bytes()
            else:
                with tarfile.open(training) as archive:
                    data = archive.extractfile(name).read()
        else:
            data = (runtime / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {name}. Check the v20 archive.")
        target = destination / name
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"Refusing to overwrite {target}")
        else:
            pending[target] = data

    destination.mkdir(parents=True, exist_ok=True)
    for target, data in pending.items():
        with target.open("xb") as output:
            output.write(data)
    print(
        f"Verified {len(manifest) - int(training is None)} artifacts, added {len(pending)} to {destination}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runtime", type=Path, help="v20 src/flag_gems/runtime directory"
    )
    parser.add_argument(
        "--training-library", type=Path, help="train-foreach-cpp.tgz or matching .so"
    )
    parser.add_argument("--destination", type=Path, default=library_dir())
    args = parser.parse_args()
    stage(args.runtime, args.training_library, args.destination)
