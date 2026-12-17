"""Condense CLI JSON without discarding failed cases or timing outliers."""
import argparse
import csv
import json
from pathlib import Path
import sys

from native_matrix import cases


def values(data):
    latency = data["inference"]
    return [round(x, 4) for x in (
        data["model_load_ms"], data["first"]["inference_ms"], latency["mean_ms"],
        latency["p50_ms"], latency["p95_ms"], latency["p99_ms"], data["total"]["mean_ms"],
        data["real_time_factor"], data["sampled_peak_rss_bytes"] / 2**20,
    )]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cases", nargs="+", choices=dict(cases()))
    parser.add_argument("--seconds", nargs="+", type=int, default=[1, 5, 10, 30, 60])
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    header = ["case", "seconds", "load_ms", "first_ms", "mean_ms", "p50_ms", "p95_ms",
              "p99_ms", "e2e_mean_ms", "rtf", "peak_rss_mib"]
    if args.reference:
        header.extend(["baseline_mean_ms", "latency_reduction_pct"])
    out.writerow([*header, "issues"])
    failed = False
    for case, _ in cases():
        if args.cases and case not in args.cases:
            continue
        for seconds in args.seconds:
            path = args.root / f"{case}-{seconds}.json"
            issues = []
            row = [case, seconds]
            try:
                data = json.loads(path.read_bytes())
                row.extend(values(data))
                first = data["first"]
                if first.get("fallback_reason"):
                    issues.append("fallback")
                if data["different_token_runs"] or data["different_warmup_token_runs"]:
                    issues.append("unstable")
                if data["warmup"] < 5 or data["iterations"] < 30:
                    issues.append("samples")
                if first["audio_duration_ms"] != seconds * 1000:
                    issues.append("duration")
                if args.reference:
                    ref = json.loads((args.reference / path.name).read_bytes())
                    old = ref["inference"]["mean_ms"]
                    row.extend([round(old, 4), round(100*(1-data["inference"]["mean_ms"]/old), 2)])
                    for key in ("threads", "warmup", "iterations"):
                        if data[key] != ref[key]:
                            issues.append(key)
                    for key in ("precision", "int8_projections", "backend", "tokens",
                                "text", "language", "emotion", "events"):
                        if first[key] != ref["first"][key]:
                            issues.append(key)
            except (KeyError, OSError, ValueError) as e:
                issues.append(str(e))
            failed |= bool(issues)
            out.writerow(row + [""] * (len(header)-len(row)) + [" ".join(issues)])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
