"""Combine full model traces from multiple devices, keeping failures visible."""
import argparse
import csv
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    seen = set()
    failed = []
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "sample", "name", "max_abs", "mean_abs", "relative_l1", "cosine"])
        for root in args.inputs:
            failed.extend(json.loads((root / "failures.json").read_bytes()))
            for path in sorted(root.glob("*.csv")):
                if path.stem in seen:
                    raise ValueError(f"duplicate trace {path.stem}")
                seen.add(path.stem)
                case, sample = path.stem.rsplit("-", 1)
                with path.open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    writer.writerow([case, sample, *(row[k] for k in
                                     ("name", "max_abs", "mean_abs", "relative_l1", "cosine"))])
                log = path.with_suffix(".log").read_text(encoding="utf-8")
                frames = [re.findall(rf"{kind} frame agreement ([0-9]+/[0-9]+)", log)
                          for kind in ("trace", "predict")]
                if len(rows) != 213 or not all(frames):
                    failed.append(path.stem)
                if rows:
                    worst = min(rows, key=lambda r: float(r["cosine"]))
                    print(path.stem, len(rows), worst["name"], worst["cosine"], *frames)
    if not seen or failed:
        raise SystemExit(f"Missing traces or failed cases {failed}")


if __name__ == "__main__":
    main()
