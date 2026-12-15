"""Convert the pinned official SenseVoiceSmall checkpoint to native layout."""
import argparse
import hashlib
from pathlib import Path

import sentencepiece as sp
import torch
from safetensors.torch import save_file

SHA256 = "833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea"


def convert(root):
    path = root / "model.pt"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("unexpected model.pt SHA256")
    state = torch.load(path, weights_only=True, map_location="cpu")
    tokenizer = sp.SentencePieceProcessor(model_file=str(root / "bpe.model"))
    if tokenizer.get_piece_size() != state["ctc.ctc_lo.bias"].numel():
        raise ValueError("CTC dimension does not match vocabulary")
    with (root / "tokens.txt").open("w", encoding="utf-8", newline="\n") as f:
        for idx in range(tokenizer.get_piece_size()):
            piece = tokenizer.id_to_piece(idx)
            if "\n" in piece or "\r" in piece:
                raise ValueError(f"multiline piece {idx}")
            print(piece, idx, file=f)

    for name, tensor in state.items():
        if tensor.ndim == 2 and name != "embed.weight":
            tensor = tensor.T
        elif name.endswith("fsmn_block.weight"):
            tensor = tensor.squeeze(1).T
        state[name] = tensor.float().contiguous()
    save_file(state, root / "model.safetensors", metadata={"layout": "sensevkoice-v1"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    convert(parser.parse_args().model_dir)
