"""Poll per-process WDDM counters during a separate 5/30 benchmark on Windows."""
import argparse
import csv
import ctypes as c
import json
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryFile

from native_matrix import cases

PDH_FMT_LARGE = 0x400
PDH_MORE_DATA = 0x800007D2


class Value(c.Structure):
    _fields_ = [("status", c.c_ulong), ("bytes", c.c_longlong)]


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("value", Value)]


def check(status):
    if status:
        raise OSError(f"PDH error 0x{status & 0xffffffff:08x}")


def read(pdh, counter, pid):
    size = c.c_ulong()
    count = c.c_ulong()

    def fetch(buf):
        return pdh.PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, c.byref(size),
                                                c.byref(count), buf) & 0xffffffff

    status = fetch(None)
    while status == PDH_MORE_DATA:
        buf = c.create_string_buffer(size.value)
        status = fetch(buf)
    check(status)
    if not count.value:
        return None
    items = (Item * count.value).from_buffer(buf)
    values = [i.value.bytes for i in items if i.name.startswith(f"pid_{pid}_")
              and i.value.status in (0, 1)]
    return sum(values) if values else None


def measure(pdh, query, counters, exe, options, audio):
    command = [exe.resolve(), "benchmark", "--input", audio, "--warmup", "5",
               "--iterations", "30", "--json", *options]
    samples = []
    # Long transcripts can fill a pipe before the counter loop sees process exit.
    with TemporaryFile() as output, subprocess.Popen(command, stdout=output) as proc:
        while proc.poll() is None:
            check(pdh.PdhCollectQueryData(query))
            point = [read(pdh, counter, proc.pid) for counter in counters]
            if None not in point:
                samples.append(point)
            time.sleep(.025)
        if proc.returncode:
            raise RuntimeError(f"benchmark exited {proc.returncode}")
        output.seek(0)
        data = json.load(output)
        if (data["first"]["backend"] != "vulkan" or data["first"]["fallback_reason"]
                or data["different_token_runs"] or data["different_warmup_token_runs"]
                or not samples):
            raise RuntimeError("unstable, fallback or no counter samples")
    return [len(samples), *map(max, zip(*samples))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio", default="scratch/5.wav")
    parser.add_argument("--device", choices=["Intel", "NVIDIA"])
    args = parser.parse_args()
    pdh = c.WinDLL("pdh")
    query = c.c_void_p()
    check(pdh.PdhOpenQueryW(None, 0, c.byref(query)))
    try:
        counters = []
        for name in ("Dedicated", "Shared"):
            counter = c.c_void_p()
            path = rf"\GPU Process Memory(*)\{name} Usage"
            check(pdh.PdhAddEnglishCounterW(query, path, 0, c.byref(counter)))
            counters.append(counter)
        with args.output.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["device", "samples", "peak_dedicated_bytes", "peak_shared_bytes"])
            for key, opts in cases():
                if key.startswith("cpu") or args.device and not key.startswith(args.device):
                    continue
                result = measure(pdh, query, counters, args.exe, opts, args.audio)
                writer.writerow([key, *result])
                print(key, *result, flush=True)
    finally:
        check(pdh.PdhCloseQuery(query))


if __name__ == "__main__":
    main()
