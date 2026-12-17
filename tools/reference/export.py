"""Run the unmodified upstream encoder without loading training dependencies."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional, Iterable

SOURCE_HASH = "55a01555f0fdd161d24fd06d82210dda39f5f494b5055a869dbde8d514dc751c"


@torch.inference_mode()
def export(args):
    src = args.source.read_bytes()
    if hashlib.sha256(src).hexdigest() != SOURCE_HASH:
        raise ValueError("Unsupported upstream model.py revision")
    src = src.decode()
    src = src[src.index("class SinusoidalPositionEncoder"):src.index("class SenseVoiceSmall")]
    exec("\n".join(line for line in src.splitlines() if not line.startswith("@tables.")), globals())
    torch.set_num_threads(4)
    enc = SenseVoiceEncoderSmall(input_size=560, output_size=512, num_blocks=50,
                                 tp_blocks=20, input_layer="pe").eval()
    state = torch.load(args.dir / "model.pt", weights_only=True, map_location="cpu")
    enc.load_state_dict({n[8:]: t for n, t in state.items() if n.startswith("encoder.")})
    params = np.fromfile(args.features, "<f4").reshape(-1, 560)
    x = torch.cat([state["embed.weight"][[0, 1, 2, 14]], torch.from_numpy(params)])[None]
    out = {}
    enc.embed.register_forward_hook(lambda m, a, y: out.update(embedding=y))
    for i, layer in enumerate([*enc.encoders0, *enc.encoders, *enc.tp_encoders]):
        def capture(fn, name):
            def wrapped(*a, **kw):
                y = fn(*a, **kw)
                out[name] = y
                return y
            return wrapped
        att = layer.self_attn
        att.forward_fsmn = capture(att.forward_fsmn, f"fsmn{i}")
        att.forward_attention = capture(att.forward_attention, f"attention{i}")
        layer.register_forward_hook(lambda m, a, y, i=i: out.update({f"layer{i}": y[0]}))
    h, _ = enc(x, torch.tensor([x.size(1)]))
    out["tp_norm"] = h
    out["logits"] = F.linear(h, state["ctc.ctc_lo.weight"], state["ctc.ctc_lo.bias"])
    args.output.mkdir(parents=True, exist_ok=True)
    for key, t in out.items():
        t.numpy().tofile(args.output / f"{key}.f32")
    ids = torch.unique_consecutive(out["logits"].argmax(-1))
    pieces = [p.rsplit(" ", 1)[0] for p in (args.dir / "tokens.txt").read_text("utf-8").splitlines()]
    print("".join(pieces[i] for i in ids.tolist() if i))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "dir", "features", "output"):
        parser.add_argument(arg, type=Path)
    export(parser.parse_args())
