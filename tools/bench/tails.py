"""Analyze ordered timings from benchmark, paired.py or crossover.py."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def records(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        reports = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        reports = json.loads(text)
        if not isinstance(reports, list):
            reports = [reports]
    for row in reports:
        report = row.get("result", row)
        if "error" in report:
            raise ValueError(f"{path}: {report['error']}")
        name = row.get("build", row.get("engine", ""))
        yield f"{path.name} {row.get('pair', '')} {name}".strip(), report


def analyze(report, stage, target):
    summary = report[stage]
    n = report["iterations"]
    result = dict(iterations=n, p50_ms=summary["p50_ms"], p95_ms=summary["p95_ms"],
                  max_ms=summary.get("max_ms", summary["p99_ms"] if n < 100 else None),
                  p95_minus_p50_ms=summary["p95_ms"] - summary["p50_ms"],
                  under_target=None, max_miss_streak=None, slowest_iteration=None,
                  slowest_breakdown_ms=None, mad_ms=None)
    series = report.get("samples_ms")
    if series is None:
        return result
    for key in ("total", "inference", "preprocessing", "decoding"):
        if len(series[key]) != n or not all(math.isfinite(x) and x >= 0 for x in series[key]):
            raise ValueError(f"invalid {key} series")
    times = series[stage]
    ordered = sorted(times)
    for q in (50, 95, 99, 100):
        key = "max_ms" if q == 100 else f"p{q}_ms"
        if not math.isclose(summary[key], ordered[(n*q + 99)//100 - 1]):
            raise ValueError(f"{key} inconsistent with samples")
    slowest = times.index(ordered[-1])
    streak = longest = 0
    for x in times:
        streak = 0 if x < target else streak + 1
        longest = max(longest, streak)
    center = median(times)
    result.update(under_target=sum(x < target for x in times), max_miss_streak=longest,
                  slowest_iteration=slowest+1, mad_ms=median(abs(x-center) for x in times),
                  slowest_breakdown_ms={key: values[slowest] for key, values in series.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--stage", choices=("inference", "total"), default="inference")
    parser.add_argument("--target", type=float, default=65.0)
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("target must be positive and finite")
    for path in args.files:
        for label, report in records(path):
            first = report["first"]
            result = analyze(report, args.stage, args.target)
            print(json.dumps(dict(run=label, stage=args.stage, target_ms=args.target,
                                  backend=first.get("backend", report.get("engine")),
                                  device=first.get("device"), precision=first.get("precision"),
                                  int8_projections=first.get("int8_projections"), duration_ms=first["audio_duration_ms"],
                                  different_token_runs=report.get("different_token_runs"),
                                  **result), allow_nan=False))


if __name__ == "__main__":
    main()
