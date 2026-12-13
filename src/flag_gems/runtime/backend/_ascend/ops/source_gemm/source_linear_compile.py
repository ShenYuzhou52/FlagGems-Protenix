"""Compile FP32 GEMM for any supported runtime dimensions with CANN opc."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parent
SOC = "Ascend910_9382"

def descriptor(name, index, shape):
    return dict(name=name, index=index, shape=shape, ori_shape=shape, format="ND",
                ori_format="ND", dtype="float32", paramType="required")


def build_one(work, spec, bias=False):
    b, m, k, n, ta, tb = spec
    name = f"gems_{'linear_bias' if bias else 'src_bmm_v2'}_{b}_{m}_{k}_{n}_{int(ta)}{int(tb)}"
    a = descriptor("x1", 0, [b, k, m] if ta else [b, m, k])
    rhs = descriptor("x2", 1, [b, n, k] if tb else [b, k, n])
    entry = dict(bin_filename=name, inputs=[a, rhs, descriptor("bias", 2, [n]) if bias else None, None],
                 outputs=[descriptor("y", 0, [b, m, n])],
                 attrs=[dict(name="adj_x1", dtype="bool", value=ta),
                        dict(name="adj_x2", dtype="bool", value=tb),
                        dict(name="offset_x", dtype="int", value=0)])
    config = work / (name + ".json")
    config.write_text(json.dumps(dict(op_type="BatchMatMulV2", op_list=[entry])))
    env = dict(os.environ, PYTHONPATH=str(SOURCE) + os.pathsep + os.getenv("PYTHONPATH", ""))
    out = work / "bin"
    out.mkdir(exist_ok=True)
    subprocess.run(["opc", str(SOURCE / "batch_matmul_v2.py"), "--main_func=batch_matmul_v2",
                    f"--input_param={config}", f"--soc_version={SOC}", "--op_mode=static",
                    "--impl_mode=enable_float_32_execution", "--op_debug_level=1",
                    f"--debug_dir={work}", f"--output={out}"], env=env, cwd=work, check=True)
    obj = out / (name + ".o")
    meta = json.loads((out / (name + ".json")).read_text())
    # Accept only three GM pointers and scalar tiling arguments folded by opc.
    # A dynamic or workspace-bearing kernel needs a different launch ABI.
    cce, = work.rglob(name + ".cce")
    signature, body = cce.read_text().split(meta["kernelName"] + "(", 1)[1].split(") {", 1)
    params = [s.strip() for s in signature.split(",")]
    pointers = 4 if bias else 3
    if (not all("__gm__" in p and "*" in p for p in params[:pointers])
            or meta.get("workspace") or meta["opParaSize"] != 0):
        raise ValueError(f"Unexpected pointer/workspace ABI in {name}")
    for p in params[pointers:]:
        match = re.fullmatch(r"int32_t (\w+)", p)
        if not match or re.search(r"\b" + match[1] + r"\b", body):
            raise ValueError(f"Nonconstant tiling parameter {p} in {name}")
    dump = subprocess.check_output(["readelf", "-x", "__CCE_KernelArgSize", obj], text=True)
    raw = re.search(r"0x00000000\s+([a-fA-F0-9]{8})", dump)
    size = int.from_bytes(bytes.fromhex(raw[1]), "little")
    if size != (8 * pointers + 4 * (len(params) - pointers) + 7) // 8 * 8:
        raise ValueError(f"Unexpected kernel argument size {size} in {name}")
    digest = hashlib.sha256(obj.read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        raise ValueError(f"Object checksum mismatch in {name}")
    return obj, dict(spec=spec, file=digest + ".o", sha256=digest, symbol=meta["kernelName"],
                     blocks=meta["blockDim"], arg_bytes=size)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("spec", nargs=6, type=int)
    parser.add_argument("--bias", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    spec = (*args.spec[:4], bool(args.spec[4]), bool(args.spec[5]))
    obj, entry = build_one(args.work, spec, args.bias)
    import shutil
    shutil.copyfile(obj, args.work / entry["file"])
    (args.work / "entry.json").write_text(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
