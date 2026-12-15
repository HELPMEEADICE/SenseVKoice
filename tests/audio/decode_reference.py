"""Generate direct SentencePiece comparison text for exported PyTorch logits."""
from pathlib import Path

import numpy as np
from sentencepiece import SentencePieceProcessor

sp = SentencePieceProcessor(model_file="models/sensevoice-small/bpe.model")
logits = np.fromfile("scratch/reference/logits.f32", dtype="<f4").reshape(-1, len(sp))
ids = logits.argmax(axis=1)
unique = ids[np.r_[True, ids[1:] != ids[:-1]]]
result = sp.decode(unique[unique != 0].tolist())
Path("scratch/audio/transcript.txt").write_text(result, encoding="utf-8")
