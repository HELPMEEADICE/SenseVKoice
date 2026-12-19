"""Measure Intel FP16 request gaps with only one recognizer alive at a time."""
import argparse
import csv
from math import ceil
import os
from pathlib import Path
from statistics import median

from resident import worker


def order(block):
    # All six permutations, in pairs with reversed order. Each mode
    # occupies each position twice, even when the machine changes speed.
    modes = ["before", "after", "keep_alive"]
    shift = (block // 2) % len(modes)
    rotated = modes[shift:] + modes[:shift]
    return rotated[::-1] if block % 2 else rotated


def measure(args, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["block", "mode", "index", "wait_ms", "predict_ms"])
    reference = None
    timings = {name: [] for name in order(0)}
    for block in range(args.blocks):
        for mode in order(block):
            exe = args.before if mode == "before" else args.after
            window = args.keep_alive_ms if mode == "keep_alive" else 0
            env = dict(os.environ, SVK_INTEL_KEEP_ALIVE_MS=str(window))
            # Alternating two live workers would let one worker's transfers
            # change the clock and queue state seen by the other one.
            with worker(exe, args, args.input, env=env) as (ids, predict):
                if reference is None:
                    reference = ids
                if ids != reference:
                    raise RuntimeError(f"{mode}: uncollapsed frame IDs differ")
                for index in range(args.samples):
                    ms, wait = predict()
                    writer.writerow([block, mode, index, wait, ms])
                    timings[mode].append(ms)
                stream.flush()
    for mode, times in timings.items():
        times.sort()
        n = len(times)
        print(f"{mode} n={n} median={median(times):.3f} "
              f"P95={times[ceil(.95 * n) - 1]:.3f} P99={times[ceil(.99 * n) - 1]:.3f} "
              f"max={times[-1]:.3f} ms over_200_ms={sum(x > 200 for x in times)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", default="models/sensevoice-small")
    parser.add_argument("--input", default="scratch/10.wav")
    parser.add_argument("--device", default="Intel")
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--gap-ms", type=int, default=300)
    parser.add_argument("--keep-alive-ms", type=int, default=350)
    parser.set_defaults(fp32=False)
    args = parser.parse_args()
    if min(args.blocks, args.samples, args.gap_ms) < 1 or not 11 <= args.keep_alive_ms <= 1000:
        parser.error("use positive blocks, samples and gap-ms, and keep-alive-ms in 11..1000")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        measure(args, stream)


if __name__ == "__main__":
    main()
