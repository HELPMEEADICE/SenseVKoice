"""Pack the official SenseVKoice v1 layout for mixed-precision GPU inference."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


SOURCE_SHA256 = "eac95ea42c70c90b477838daa814ba7db01581eab3fffcb1c7cc610ec4202269"
LAYOUT = "sensevkoice-v1-fp16"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keep_float(name):
    """Match the model's embedding, normalization and block 49 FFN exceptions."""
    return (
        name == "embed.weight"
        or name.startswith("encoder.encoders.48.feed_forward.")
        or name.split(".")[-2] in {"norm1", "norm2", "after_norm", "tp_norm"}
    )


def pack(model_dir):
    source = model_dir / "model.safetensors"
    dest = model_dir / "model.fp16.safetensors"
    if digest(source) != SOURCE_SHA256:
        raise ValueError("unexpected model.safetensors SHA256, expected pinned v1 conversion")
    with safe_open(source, framework="numpy") as f:
        if f.metadata() != {"layout": "sensevkoice-v1"} or len(f.keys()) != 917:
            raise ValueError("unexpected source layout")
        tensors = {}
        for name in f.keys():
            value = f.get_tensor(name)
            if value.dtype != np.float32:
                raise ValueError(f"expected FP32 for {name}")
            with np.errstate(over="raise", invalid="raise"):
                tensors[name] = value if keep_float(name) else value.astype(np.float16)

        # Use a sibling file so the final replace is atomic, including on Windows.
        with NamedTemporaryFile(dir=model_dir, suffix=".safetensors", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            save_file(tensors, pending, metadata={"layout": LAYOUT})
            with safe_open(pending, framework="numpy") as check:
                if check.keys() != f.keys() or check.metadata() != {"layout": LAYOUT}:
                    raise ValueError("unexpected packed header")
                for name, value in tensors.items():
                    actual = check.get_tensor(name)
                    if actual.dtype != value.dtype or not np.array_equal(actual, value):
                        raise ValueError(f"failed to verify {name}")
                    del actual
            sha = digest(pending)
            os.replace(pending, dest)
        finally:
            pending.unlink(missing_ok=True)
    print(f"{dest} {dest.stat().st_size} bytes SHA256 {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    pack(parser.parse_args().model_dir)
