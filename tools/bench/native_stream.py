"""Time repeated PCM16 clips in one long-lived CLI stream with partial results."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import soundfile as sf

from native_matrix import cases, save


def run(exe, opts, payload):
    samples = []
    events = []
    with subprocess.Popen([exe, "stream", "--json", *opts], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for i in range(36):
                start = perf_counter()
                # Feed 100 ms PCM chunks without wall-clock pacing. The quiet tail
                # forces a final event before the next utterance enters the pipe.
                for pos in range(0, len(payload), 3200):
                    proc.stdin.write(payload[pos:pos+3200])
                proc.stdin.flush()
                segment = []
                while True:
                    event = json.loads(proc.stdout.readline())
                    if event.pop("segment") != i:
                        raise ValueError("unexpected stream boundary")
                    segment.append(event)
                    if event["is_final"]:
                        break
                samples.append((perf_counter() - start) * 1000)
                events.append(segment)
        finally:
            proc.stdin.close()
        if proc.stdout.read() or proc.wait():
            raise RuntimeError("stream did not terminate cleanly")
    hot = sorted(samples[6:])
    return dict(first_ms=samples[0], warmup_ms=samples[1:6], samples_ms=samples[6:],
                mean_ms=statistics.mean(hot), **{f"p{q}_ms": hot[math.ceil(.3*q)-1]
                                                for q in (50, 95, 99)}, events=events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cases", nargs="+", choices=dict(cases()))
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pcm, rate = sf.read("scratch/5.wav", dtype="int16")
    if rate != 16000 or pcm.shape != (80000,):
        raise ValueError("expected five seconds of 16 kHz mono")
    payload = pcm.astype("<i2").tobytes() + bytes(32000)
    failures = []
    for key, opts in cases():
        if args.cases and key not in args.cases:
            continue
        result = run(args.exe.resolve(), opts, payload)
        save(args.output / f"{key}.json", result)
        print(key, result["mean_ms"], flush=True)
        if args.reference:
            ref = json.loads((args.reference / f"{key}.json").read_bytes())
            if ref["events"] != result["events"]:
                failures.append(key)
    if failures:
        raise SystemExit(f"event mismatches {failures}")


if __name__ == "__main__":
    main()
