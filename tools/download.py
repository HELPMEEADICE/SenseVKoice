"""Fetch pinned upstream files and verify bytes before replacing any asset."""
from pathlib import Path
import hashlib, subprocess, argparse
p = argparse.ArgumentParser()
p.add_argument('dir', nargs='?', type=Path, default=Path('models/sensevoice-small'))
p.add_argument('--sample', action='store_true')
a = p.parse_args()
a.dir.mkdir(exist_ok=True, parents=True)
url = 'https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/'
files = {
'model.pt': '833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea',
'am.mvn': '29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5',
'bpe.model': 'aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8',
'config.yaml': 'f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19'}
if a.sample:
    files['zh.mp3'] = '0e64de19e4ff9a02e682955c9112f32d2317cfdbb5bc2f3504664044c993f195'
def digest(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
for name, sha in files.items():
    path = a.dir / name
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f'{path} checksum mismatch, preserving local file')
        continue
    source = {'bpe.model':'chn_jpn_yue_eng_ko_spectok.bpe.model','zh.mp3':'example/zh.mp3'}.get(name,name)
    tmp = path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-fL','--retry','3',url+source,'-o',tmp], check=True)
    if digest(tmp) != sha:
        raise ValueError(f'checksum mismatch {name}')
    tmp.replace(path)
if a.sample:
    import soundfile as sf
    x, rate = sf.read(a.dir/'zh.mp3')
    sf.write(a.dir/'zh.wav', x, rate, subtype='PCM_16')
