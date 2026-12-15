"""Alternate complete runs of Sherpa CPU INT8 and a native Vulkan recognizer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executable")
parser.add_argument("output", type=Path)
parser.add_argument("--device", default="Intel")
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--input", default="scratch/5.wav")
parser.add_argument("--pairs", type=int, default=3)
parser.add_argument('--intel-int8',action='store_true')
args = parser.parse_args()
if min(args.threads, args.pairs) <= 0:
    parser.error("threads and pairs must be positive")

engines = [
    ("sherpa", [sys.executable, "tools/bench/sherpa.py", args.input, str(args.threads)]),
    ("vulkan", [args.executable, "benchmark", "--backend", "vulkan", "--device", args.device,
                "--precision", "fp16", "--input", args.input, "--warmup", "5",
                "--iterations", "30", "--json"]),
]
if args.intel_int8: engines[1][1].append("--intel-int8")
with args.output.open("x", encoding="utf-8") as stream:
    for pair in range(args.pairs):
        for name, command in (engines if pair % 2 == 0 else reversed(engines)):
            data = json.loads(subprocess.check_output(command))
            first = data["first"]
            if name == "vulkan" and (first["backend"] != "vulkan" or
                                     first["precision"] != "fp16" or (args.intel_int8 and not first["int8_projections"]) or data["different_token_runs"]):
                raise RuntimeError(data)
            if data["warmup"] != 5 or data["iterations"] != 30:
                raise RuntimeError("unexpected run count")
            print(json.dumps(dict(pair=pair, engine=name, result=data), ensure_ascii=False),
                  file=stream, flush=True)
            print(pair, name, data["inference"], flush=True)
