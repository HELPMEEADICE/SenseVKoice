"""Require identical frame IDs and all named f32 tensors from two frames builds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def capture(exe, args, wav, folder):
    cmd = [exe, args.model_dir, args.device]
    if args.fp32:
        cmd.append("--fp32")
    line = subprocess.check_output([*cmd, "--trace-dir", folder, wav]).decode("utf-8").rstrip()
    if not line.startswith(wav + " "):
        raise RuntimeError(f"{exe} did not return frame IDs for {wav}")
    ids = json.loads(line[len(wav) + 1:])
    files = {p.name: p for p in folder.glob("*.f32")}
    if not ids or not {"embedding.f32", "tp_norm.f32", "logits.f32"} <= files.keys():
        raise RuntimeError(f"{exe} returned an incomplete trace for {wav}")
    return ids, files


def compare(args, wav):
    with TemporaryDirectory() as tmp:
        a, old = capture(args.before, args, wav, Path(tmp) / "before")
        b, new = capture(args.after, args, wav, Path(tmp) / "after")
        if a != b:
            raise RuntimeError(f"Frame IDs differ for {wav}")
        if old.keys() != new.keys():
            raise RuntimeError(f"Tensor names differ for {wav}: {old.keys() ^ new.keys()}")
        digest = sha256()
        for name in sorted(old):
            raw = old[name].read_bytes()
            if not raw or raw != new[name].read_bytes():
                raise RuntimeError(f"Empty or differing tensor for {wav}: {name}")
            digest.update(raw)
    precision = "fp32" if args.fp32 or args.device.lower() == "cpu" else "fp16"
    return dict(input=wav, device=args.device, precision=precision, identical_frames=len(a),
                identical_tensors=len(old), sorted_tensor_bytes_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--model-dir", default="models/sensevoice-small")
    parser.add_argument("--device", required=True)
    parser.add_argument("--fp32", action="store_true", help="use FP32 on the selected GPU")
    parser.add_argument("--input", nargs="+", required=True)
    args = parser.parse_args()
    for wav in args.input:
        print(json.dumps(compare(args, wav)), flush=True)


if __name__ == "__main__":
    main()
