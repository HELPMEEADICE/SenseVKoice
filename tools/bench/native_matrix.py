"""Collect full benchmark samples in fresh processes. Run from the model workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
from scipy.signal import resample_poly
import soundfile as sf


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def cases():
    for gpu in ("NVIDIA", "Intel"):
        for precision in ("fp16", "fp32"):
            args = ["--backend", "vulkan", "--device", gpu, "--precision", precision]
            yield f"{gpu}-{precision}", args
            if gpu == "Intel" and precision == "fp16":
                yield "Intel-int8", [*args, "--intel-int8"]
    for n in (4, 8, 1):
        yield f"cpu-{n}", ["--backend", "cpu", "--threads", str(n)]


def bench(cmd, path):
    rss = 0
    with path.with_suffix(".err").open("wb") as err, path.with_suffix(".out").open("wb") as out:
        with subprocess.Popen(cmd, stdout=out, stderr=err) as p:
            proc = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    info = proc.memory_info()
                    rss = max(rss, getattr(info, "peak_wset", info.rss))
                except psutil.NoSuchProcess:
                    break
                time.sleep(.05)
    if p.returncode:
        raise RuntimeError(f"{path} exited {p.returncode}")
    data = json.loads(path.with_suffix(".out").read_bytes())
    data["sampled_peak_rss_bytes"] = rss
    save(path, data)
    print(round(data["inference"]["mean_ms"], 3), flush=True)
    if data["different_token_runs"] or data["different_warmup_token_runs"] or data["first"].get("fallback_reason"):
        raise ValueError(f"unstable or fallback in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=dict(cases()))
    parser.add_argument("--seconds", nargs="+", type=int, default=[5, 1, 10, 30, 60])
    args = parser.parse_args()
    exe = args.exe.resolve()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    devices = json.loads(subprocess.check_output([exe, "devices", "--json"]))
    save(root / "devices.json", devices)
    save(root / "binary.json", dict(path=str(exe), sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                                   bytes=exe.stat().st_size))
    x, rate = sf.read("models/sensevoice-small/zh.wav")
    x = resample_poly(x, 16000, rate)
    failures = []
    for n in args.seconds:
        wav = root / f"{n}.wav"
        sf.write(wav, np.resize(x, 16000*n), 16000, subtype="PCM_16")
        for key, opts in cases():
            if args.cases and key not in args.cases:
                continue
            print(key, n, flush=True)
            try:
                bench([exe, "benchmark", "--input", wav, "--json", "--warmup", "5",
                       "--iterations", "30", *opts], root / f"{key}-{n}.json")
            except (RuntimeError, ValueError) as e:
                failures.append(str(e))
                print(e, flush=True)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
