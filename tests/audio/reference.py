"""Generate deterministic Kaldi-native-fbank + LFR + CMVN parity fixtures."""
import argparse
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("wav", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
x, rate = sf.read(args.wav, dtype="float32", always_2d=True)
x = resample_poly(x.mean(1), 16000, rate).astype("<f4")
x.tofile(args.output / "pcm.f32")
opts = knf.FbankOptions()
opts.frame_opts.dither = 0
opts.frame_opts.window_type = "hamming"
opts.mel_opts.num_bins = 80
opts.mel_opts.high_freq = 0
fb = knf.OnlineFbank(opts)
fb.accept_waveform(16000, x * 32768)
fb.input_finished()
mat = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
mat.tofile(args.output / "fbank.f32")
centers = np.arange(0, len(mat), 6)
idx = np.clip(centers[:, None] + np.arange(-3, 4), 0, len(mat)-1)
lfr = mat[idx].reshape(-1, 560)
lfr.tofile(args.output / "lfr.f32")
rows = (args.model / "am.mvn").read_text().splitlines()
shift, scale = [np.array(line.split()[3:-1], dtype="<f4") for line in rows
                if line.startswith("<LearnRateCoef>")]
cmvn = (lfr + shift) * scale
cmvn.tofile(args.output / "cmvn.f32")
print("FBank", mat.shape, "CMVN", cmvn.shape)
