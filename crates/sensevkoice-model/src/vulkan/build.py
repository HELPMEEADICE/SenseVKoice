"""Regenerate embedded modules offline with glslangValidator and SPIRV-Tools."""
import os
from pathlib import Path
from subprocess import run

os.chdir(Path(__file__).resolve().parent)
Path("spv").mkdir(exist_ok=True)


def compile_shader(name, source, *defines):
    path = f"spv/{name}.spv"
    if "DOT" in defines or source == "nv_coop":
        target = "vulkan1.3"
    elif "HALF" in defines or source.startswith("intel") or source == "sparse_down":
        target = "vulkan1.2"
    else:
        target = "vulkan1.1"
    run(["glslangValidator", "--target-env", target, "-o", path + ".raw",
         *(f"-D{x}" for x in defines), f"{source}.comp"], check=True)
    run(["spirv-opt", "-O", "--strip-debug", path + ".raw", "-o", path], check=True)
    os.remove(path + ".raw")
    run(["spirv-val", "--target-env", target, path], check=True)


for suffix, defs in [("32", []), ("16", ["HALF"])]:
    for name in ["qk", "av", "norm", "fsmn", "top", "add"]:
        compile_shader(name + suffix, name, *defs)
    compile_shader("fsmn_residual" + suffix, "fsmn", *defs, "RESIDUAL_ONLY")
    compile_shader("warp" + suffix, "av", *defs, "WARP")
    compile_shader("gemm" + suffix, "gemm", *defs, "ROWS=4")
    compile_shader("nv" + suffix, "gemm", *defs, "ROWS=2")
compile_shader("direct", "intel", "HALF", "DIRECT", "PAIRED", "ROWS=8")
compile_shader("compact", "intel", "HALF", "DIRECT", "ROWS=8")
compile_shader("sparse_up", "sparse_up", "HALF")
compile_shader("sparse_down", "sparse_down", "HALF")
compile_shader("compact32", "intel", "DIRECT", "ROWS=8")
compile_shader("sparse_up32", "intel", "DIRECT", "ROWS=8", "SPARSE_UP")
compile_shader("sparse_down32", "sparse_down")
compile_shader("intel", "intel", "HALF", "ROWS=8")
compile_shader("pack", "pack", "HALF")
compile_shader("quant", "quant", "HALF")
for rows in (4, 8):
    compile_shader(f"dot{rows}", "intel", "HALF", "DOT", f"ROWS={rows}")

compile_shader("dot_single", "intel", "HALF", "DOT", "ROWS=8", "SINGLE")
compile_shader("softmax", "softmax")
compile_shader("soft_local", "soft_local")
compile_shader("intel_norm_residual16", "norm_sg", "HALF", "LANES=8", "RESIDUAL")
for suffix, defs in [("32", []), ("16", ["HALF"])]:
    compile_shader("intel_norm" + suffix, "norm_sg", *defs, "LANES=8")
    compile_shader("nv_norm" + suffix, "norm_sg", *defs, "LANES=32")
    compile_shader("intel_qk" + suffix, "intel_qk", *defs)
    compile_shader("intel_av" + suffix, "intel_av", *defs)
    compile_shader("wide" + suffix, "intel", *defs, "WIDE", "ROWS=8")


for rows in (4, 8):
    compile_shader(f"nv_fp32_128x{rows * 4}", "gemm", "COLS=32", f"ROWS={rows}")
compile_shader("nv_active", "nv_active")
compile_shader("nv_sparse", "nv_sparse")
compile_shader("nv_short", "nv_short", "HALF")
compile_shader("nv_tiny", "nv_tiny", "HALF")
compile_shader("nv_medium", "nv_medium", "HALF")
compile_shader("nv_pack", "nv_pack", "HALF")
compile_shader("nv_panel", "nv_panel", "HALF")
for cols in (16, 32):
    compile_shader(f"nv_coop{cols}", "nv_coop", "HALF", f"BLOCK={cols // 8}")
