# Offline audio and CTC

## Pipeline

The [model config](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/config.yaml), [FunASR WavFrontend](https://github.com/modelscope/FunASR/blob/main/funasr/frontends/wav_frontend.py) and [FunASR Kaldi adapter](https://github.com/modelscope/FunASR/blob/main/funasr/utils/fbank.py) define the frontend. Parameters are fixed to SenseVoice Small. The Rust implementation uses hound and rustfft.

- Input is mono normalized f32 PCM or 16-bit integer / 32-bit float WAV at 1–384 kHz. Channels are averaged. Empty or nonfinite PCM is rejected. The resampler uses a symmetric Blackman-windowed sinc with 32 lobes per side and a cutoff at 95% of the lower Nyquist frequency. It returns ceil(N × 16000 / input rate) samples. At 16 kHz it bypasses filtering.
- Frames contain 400 samples with a 160-sample shift. Incomplete trailing frames are discarded. Inputs under 25 ms are zero-extended to one frame for stable FFT and mel dimensions. This differs from WavFrontend's shortened window on very short clips. Empty input is an error. Silence goes through the network.
- Scale by 32768, remove frame mean, apply 0.97 pre-emphasis with first-sample replication, multiply by a symmetric Hamming window and run a 512-point FFT. Sum power through 80 triangular filters on the Kaldi mel scale from 20 to 8000 Hz, floor at f32 epsilon and take natural logs. Dither is fixed to zero in both Rust and the deterministic reference. WavFrontend's constructor defaults to 1.
- Stack seven neighboring frames around indices 0, 6, 12, … and replicate both edges. Apply (x + shift) × scale using two 560-entry vectors in am.mvn. The single-utterance inference path requires no sequence padding. The padded helper returns separate zero-padded features and a boolean key mask including four valid query positions.
- The optional Vad trait returns ordered, non-overlapping 16 kHz sample ranges. The library's default segmentation keeps all audio and splits near low-energy 10 ms windows up to one second before each limit. Short pauses and continuous speech can still yield cuts inside a word. Segment merging preserves token IDs and distinct events, inserts spaces for English and Korean, and emits null for conflicting metadata. WAV files are read into memory in full.
- CTC uses greedy argmax, selects the first index on ties, collapses runs, and removes blank ID 0 in that order. Official tokens.txt contains 25,055 ordered SentencePiece pieces. The decoder restores spaces from ▁ and extracts language, emotion and event tags. Query language and ITN choice are supplied upstream in the model. ITN tags remain in the ID list and are omitted from the plain transcript. No extra number-conversion rules are applied.

## Reproduce the feature and decoder checks

Use a converted model and the upstream zh.wav fixture in models/sensevoice-small, plus the verified upstream source described in the model documentation. Development-only Python packages are numpy, scipy, soundfile, kaldi-native-fbank, torch and sentencepiece.

```sh
python tests/audio/reference.py models/sensevoice-small models/sensevoice-small/zh.wav scratch/audio
python tools/reference/export.py scratch/model-pinned.py models/sensevoice-small scratch/audio/cmvn.f32 scratch/reference
python tests/audio/decode_reference.py
cargo test -p sensevkoice-audio -p sensevkoice-decoder -- --include-ignored --nocapture
```

Observed on the 5.616 s mono 48 kHz Chinese WAV under Windows. The PCM comparison uses SciPy resample_poly. Both feature paths then consume the **same SciPy PCM** to isolate FFT and filter differences. Relative L1 is sum of absolute errors divided by sum of absolute reference values.

| Stage | Max absolute | Mean absolute | Relative L1 | Cosine |
|---|---:|---:|---:|---:|
| PCM | 0.013057 | 0.00025703 | 0.003596 | 0.999980906456 |
| FBank, 560 × 80 | 2.7561e-4 | 1.1706e-6 | 8.2509e-8 | >0.999999999999 |
| LFR, 94 × 560 | 2.7561e-4 | 1.1717e-6 | 8.2958e-8 | >0.999999999999 |
| CMVN, 94 × 560 | 4.2588e-5 | 1.7474e-7 | 2.8637e-7 | >0.999999999999 |

The PCM gate uses cosine above 0.999 to accommodate different anti-alias filters. A separate 48 kHz tone test checks 1 kHz passband and 12 kHz rejection within 0.001 absolute amplitude. Feature regression gates on this fixture are max below 0.001 and mean below 0.00001 to allow variation in f32 FFT rounding. These thresholds describe the fixture only.

Rust decoding of the exported PyTorch logits matched Python SentencePiece exactly on this utterance, including zh, NEUTRAL, Speech and withitn. The transcript was “开放时间早上9点至下午5点。” This checks reference agreement. No ground-truth CER or WER was measured.
