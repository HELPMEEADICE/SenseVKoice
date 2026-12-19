"""Compare two release builds of the frames example, one prediction at a time."""
import argparse
from contextlib import contextmanager
from itertools import groupby
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import subprocess
import time


@contextmanager
def worker(exe, args, wav, *, env=None):
    # Start the second process only after the first has finished loading and
    # executed the graph once. Only one worker receives a request at a time.
    cmd = [exe, args.model_dir, args.device]
    if args.fp32:
        cmd.append("--fp32")
    cmd.extend(["--replay", wav])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            line = proc.stdout.readline().decode("utf-8").rstrip()
            if not line.startswith(wav + " "):
                raise RuntimeError(f"{exe}: failed to initialize {wav}")
            ids = json.loads(line[len(wav) + 1:])

            def predict():
                # The delay is outside the timed model call. Use idle.py
                # for policies that perform work during the request gap.
                wait_ms = 0.0
                if args.gap_ms:
                    start = time.perf_counter()
                    time.sleep(args.gap_ms / 1000)
                    wait_ms = (time.perf_counter() - start) * 1000
                proc.stdin.write(b"\n")
                proc.stdin.flush()
                reply = proc.stdout.readline()
                if not reply:
                    raise RuntimeError(f"{exe}: prediction failed for {wav}")
                ms = float(reply)
                if not isfinite(ms) or ms <= 0:
                    raise ValueError(reply)
                return ms, wait_ms

            yield ids, predict
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"{exe}: worker failed")


def collapse(ids):
    return [token for token, _ in groupby(ids) if token]


def compare(args, wav):
    first, second = (args.after, args.before) if args.reverse else (args.before, args.after)
    with worker(first, args, wav) as (a, left), worker(second, args, wav) as (b, right):
        if len(a) != len(b) or collapse(a) != collapse(b):
            raise RuntimeError(f"CTC mismatch for {wav}")
        changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if args.exact and changed:
            raise RuntimeError(f"Frame IDs differ for {wav} at indices {changed}")
        warmup, samples, waits = [], [], []
        for i in range(args.warmup + args.pairs):
            pair = [left(), right()] if i % 2 == 0 else [right(), left()][::-1]
            if args.reverse:
                pair.reverse()
            times, delays = zip(*pair)
            (warmup if i < args.warmup else samples).append(times)
            if args.gap_ms and i >= args.warmup:
                waits.append(delays)
    before, after = zip(*samples)
    reduction = median(100 * (1 - y / x) for x, y in samples)
    p95 = ceil(0.95 * len(samples)) - 1
    p99 = ceil(0.99 * len(samples)) - 1
    print(f"{wav} {median(before):.3f} -> {median(after):.3f} ms, "
          f"P95 {sorted(before)[p95]:.3f} -> {sorted(after)[p95]:.3f} ms, "
          f"P99 {sorted(before)[p99]:.3f} -> {sorted(after)[p99]:.3f} ms, "
          f"median paired reduction {reduction:+.2f}%, "
          f"faster in {sum(y < x for x, y in samples)}/{len(samples)} pairs", flush=True)
    return dict(device=args.device, precision="fp32" if args.fp32 or args.device.lower() == "cpu" else "fp16",
                input=wav, frames=len(a), changed_frames=changed,
                tokens=collapse(a), warmup=args.warmup, warmup_ms=warmup,
                reverse=args.reverse, gap_ms=args.gap_ms, waits_ms=waits, pairs_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--fp32", action="store_true", help="use FP32 on the selected GPU")
    parser.add_argument("--reverse", action="store_true",
                        help="load and run the candidate first, still report before then after")
    parser.add_argument("--exact", action="store_true",
                        help="also require identical frame IDs before CTC collapse")
    parser.add_argument("--model-dir", default="models/sensevoice-small")
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--gap-ms", type=int, default=0,
                        help="idle before every timed or warmup call, outside prediction")
    args = parser.parse_args()
    if args.warmup < 0 or args.pairs < 1 or args.gap_ms < 0:
        parser.error("require warmup >= 0, pairs >= 1 and gap-ms >= 0")
    with args.output.open("x", encoding="utf-8") as stream:
        for wav in args.input:
            print(json.dumps(compare(args, wav)), file=stream, flush=True)


if __name__ == "__main__":
    main()
