"""Serial AB/BA benchmark. Always retains both timings, including outliers."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import psutil

from native_matrix import cases, save
from native_summary import values


def idle(exes):
    # Do not run against another measured process, build or validation run.
    busy = {"rustc", "cargo", "glslangvalidator", "spirv-opt", "compare", "profile",
            "sensevkoice", "original"} | {p.stem.lower() for p in exes}
    start = time.monotonic()
    while time.monotonic() - start < 120:
        running = {Path(p.info["name"] or "").stem.lower()
                   for p in psutil.process_iter(["name"], ad_value=None)}
        load = psutil.cpu_percent(interval=0.5)
        if not running & busy and load < 20:
            return load
    raise RuntimeError(f"host busy {running & busy}, CPU {load}%")


def run(exe, opts, wav, path, exes):
    load = idle(exes)
    psutil.cpu_percent()
    cmd = [exe, "benchmark", "--input", wav, *opts,
           "--warmup", "5", "--iterations", "30", "--json"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        child = psutil.Process(proc.pid)
        start = time.monotonic()
        # Drain stdout even for long JSON transcripts.
        rss = 0
        cpu = 0
        while True:
            try:
                info = child.memory_info()
                rss = max(rss, getattr(info, "peak_wset", info.rss))
                times = child.cpu_times()
                cpu = times.user + times.system
            except psutil.NoSuchProcess:
                pass
            try:
                data, _ = proc.communicate(timeout=.1)
                break
            except subprocess.TimeoutExpired:
                pass
    elapsed = time.monotonic() - start
    if proc.returncode:
        raise RuntimeError(f"{cmd} failed with {proc.returncode}")
    result = json.loads(data)
    result.update(sampled_peak_rss_bytes=rss, idle_cpu_pct=load,
                  other_cpu_pct=max(0, psutil.cpu_percent()-100*cpu/elapsed/psutil.cpu_count()))
    save(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=dict(cases()), default=list(dict(cases())))
    parser.add_argument("--seconds", nargs="+", type=int, default=[1, 5, 10, 30, 60])
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs <= 0 or any(os.getenv(k) for k in (
            "SVK_PORTABLE", "SVK_WIDE_ACCUM", "VK_INSTANCE_LAYERS", "VK_LAYER_VALIDATE_SYNC")):
        parser.error("use positive pair count and disable validation and kernel overrides")
    exes = [args.before.resolve(), args.after.resolve()]
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    save(root/"inputs.json", {p.name: digest(p) for p in
         [args.audio/f"{s}.wav" for s in args.seconds]})
    save(root/"versions.json", [digest(exe) for exe in exes])
    with (root/"runs.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "seconds", "pair", "order", "build", "load_ms", "first_ms",
                         "mean_ms", "p50_ms", "p95_ms", "p99_ms", "e2e_mean_ms", "rtf",
                         "peak_rss_mib", "idle_cpu_pct", "other_cpu_pct"])
        for key in args.cases:
            opts = dict(cases())[key]
            cpu = key.startswith("cpu")
            for seq, seconds in enumerate(args.seconds):
                ref = None
                measurements = [[], []]
                for pair in range(args.pairs):
                    for order in range(2):
                        idx = order ^ ((pair + seq) % 2)
                        build = ("before", "after")[idx]
                        name = f"{key}-{seconds}-{pair}-{build}"
                        result = run(exes[idx], opts, args.audio/f"{seconds}.wav",
                                     root/f"{name}.json", exes)
                        first = result["first"]
                        sig = [first[k] for k in ("tokens", "text", "language", "emotion", "events")]
                        if not cpu:
                            sig.append(first["device"])
                        if ref is None:
                            ref = sig
                        if (ref != sig or first["fallback_reason"] or result["different_token_runs"]
                                or result["different_warmup_token_runs"]
                                or result["threads"] != (int(key.split("-")[1]) if cpu else 4)
                                or first["backend"] != ("cpu" if cpu else "vulkan")
                                or first["precision"] != ("fp32" if cpu or "fp32" in key else "fp16")
                                or first["int8_projections"] != ("int8" in key)
                                or first["audio_duration_ms"] != seconds * 1000
                                or result["warmup"] != 5 or result["iterations"] != 30):
                            raise ValueError(f"recognition or configuration mismatch in {name}")
                        writer.writerow([key, seconds, pair, order, build, *values(result),
                                         result["idle_cpu_pct"], round(result["other_cpu_pct"], 2)])
                        f.flush()
                        measurements[idx].append(result["inference"]["mean_ms"])
                        print(name, round(measurements[idx][-1], 3), flush=True)
                print(key, seconds, "median means", *map(median, measurements), flush=True)


if __name__ == "__main__":
    main()
