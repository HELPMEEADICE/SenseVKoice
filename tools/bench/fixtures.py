"""Construct repeatable 16 kHz 5 and 10 second workloads with speech."""
from pathlib import Path
import soundfile as sf
from scipy.signal import resample_poly
import numpy as np
out = Path('scratch')
out.mkdir(exist_ok=True)
x,s = sf.read('models/sensevoice-small/zh.wav')
x = resample_poly(x,16000,s)
for n in (5,10):
    sf.write(out/f'{n}.wav',np.tile(x,2)[:16000*n],16000,subtype='PCM_16')
