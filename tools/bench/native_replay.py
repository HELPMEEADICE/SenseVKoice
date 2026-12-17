"""Replay each backend against the same backend in a saved CLI build."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import soundfile as sf

from native_matrix import cases, save


def recordings():
    for lang in ("zh", "en", "ja", "ko", "yue"):
        wav = Path("scratch") / f"{lang}.wav"
        for mode in ("auto", lang):
            yield f"{lang}-{mode}", ["transcribe", wav, "--language", mode], None
    yield "zh-no-itn", ["transcribe", "scratch/zh.wav", "--no-itn"], None
    pcm, rate = sf.read("scratch/5.wav", dtype="int16")
    if rate != 16000 or pcm.ndim != 1:
        raise ValueError("Expected mono 16 kHz")
    yield "stream", ["stream"], pcm.astype("<i2").tobytes()


def run(exe, options, cmd, pcm):
    start = time.perf_counter()
    data = subprocess.check_output([exe, *cmd, *options, "--json"], input=pcm)
    wall_ms = 1000 * (time.perf_counter() - start)
    if pcm is not None:
        events = [json.loads(line) for line in data.splitlines()]
        if not any(e["is_final"] for e in events):
            raise ValueError("No final events")
        return {"events": events, "wall_ms": wall_ms}
    result = json.loads(data)
    backend = options[options.index("--backend") + 1]
    precision = "fp16" if "fp16" in options else "fp32"
    if (result.get("fallback_reason") or not result["text"] or result["backend"] != backend
            or result["precision"] != precision or result["int8_projections"] != ("--intel-int8" in options)):
        raise ValueError(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cases", nargs="+", choices=dict(cases()))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    archived = {}
    if args.reference and args.reference.is_file():
        for line in args.reference.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            archived[item["case"], item["sample"]] = item
    failed = []
    for key, options in cases():
        if args.cases and key not in args.cases:
            continue
        for name, cmd, pcm in recordings():
            path = args.output / f"{key}-{name}.json"
            print(path.name, flush=True)
            try:
                result = run(args.exe.resolve(), options, cmd, pcm)
                save(path, result)
                if args.reference:
                    original = (archived[key, name] if archived else
                                json.loads((args.reference / path.name).read_bytes()))
                    fields = ("events",) if pcm else (
                        "tokens", "text", "language", "emotion", "events")
                    for field in fields:
                        if result[field] != original[field]:
                            failed.append(f"{path.name} {field}")
            except (ValueError, subprocess.CalledProcessError, KeyError, OSError) as e:
                failed.append(f"{path.name} {e}")
    save(args.output / "failures.json", failed)
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
