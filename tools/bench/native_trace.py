"""Compare both Chinese and Korean captures with an upstream PyTorch reference."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from native_matrix import cases, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path, help="compare example")
    p.add_argument("devices", type=Path, help="devices.json from native_matrix.py")
    p.add_argument("references", type=Path, help="PyTorch output containing audio/ and koa/")
    p.add_argument("output", type=Path)
    p.add_argument("--cases", nargs="+", choices=dict(cases()))
    p.add_argument("--legacy", action="store_true", help="original trace lacks tp_norm")
    p.add_argument("--dump", type=Path, help="directory for instrumented baseline tensor dumps")
    p.add_argument("--per-case", action="store_true", help="use traces from the matching baseline device")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    devices = json.loads(args.devices.read_bytes())
    names = {"embedding", "logits"} | {f"{n}{i}" for n in ("layer", "attention", "fsmn") for i in range(70)}
    if not args.legacy:
        names.add("tp_norm")
    failed = []
    for key, options in cases():
        if key in ("cpu-1", "cpu-8") or args.cases and key not in args.cases:
            continue
        env = os.environ.copy()
        env.pop("SVK_PROFILE_INT8", None)
        env.pop("SVK_BURN_ONLY", None)
        flags = []
        if "--device" in options:
            vendor = options[options.index("--device")+1]
            idx, = [d["index"] for d in devices if vendor in d["name"]]
            flags.append(str(idx))
            if "fp16" in options:
                flags.append("fp16")
            if "--intel-int8" in options:
                env["SVK_PROFILE_INT8"] = "1"
        for sample in ("audio", "koa"):
            name = f"{key}-{sample}"
            print(name, flush=True)
            ref = args.references / (name if args.per_case else sample)
            if args.dump:
                env["SVK_DUMP"] = str(args.dump / name)
            csv_path = args.output / f"{name}.csv"
            log_path = args.output / f"{name}.log"
            with csv_path.open("wb") as out, log_path.open("wb") as err:
                run = subprocess.run([args.exe.resolve(), "models/sensevoice-small",
                                      f"scratch/{sample}/cmvn.f32", ref, *flags],
                                     env=env, stdout=out, stderr=err)
            with csv_path.open() as file:
                records = list(csv.DictReader(file))
            if run.returncode or len(records) != len(names) or {r["name"] for r in records} != names:
                failed.append(name)
    save(args.output / "failures.json", failed)
    if failed:
        raise SystemExit(str(failed))


if __name__ == "__main__":
    main()
