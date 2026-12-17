"""Fetch verified SenseVKoice weights or the original conversion inputs."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = 'https://www.modelscope.cn/models/HELPMEEADICE/SenseVoiceSmall-SenseVKoice-Safetensors/resolve/0a78ef93fa6ef0ddda0824af23eb1fb9f57671b1/'
UPSTREAM = 'https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/'
CMVN = '29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5'
READY = {
    'am.mvn': CMVN,
    'tokens.txt': 'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc',
    'model.safetensors': 'eac95ea42c70c90b477838daa814ba7db01581eab3fffcb1c7cc610ec4202269',
    'model.fp16.safetensors': '9cf9ecfc3158754a67ca18bd893506e61845056fb472596b0d8341eb8eaeb6dc',
}
ORIGINAL = {
    'am.mvn': CMVN,
    'model.pt': '833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea',
    'bpe.model': 'aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8',
    'config.yaml': 'f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(path, url, sha):
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f'{path} checksum mismatch, preserving local file')
        return
    print(f'Downloading {path}', flush=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as output:
        tmp = Path(output.name)
    try:
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as response, tmp.open('wb') as target:
                    shutil.copyfileobj(response, target, 1024 * 1024)
                if digest(tmp) != sha:
                    raise OSError(f'checksum mismatch for {path}')
                break
            except OSError as error:
                if attempt == 3:
                    raise
                print(f'Retrying {path} ({error})', flush=True)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dir', nargs='?', type=Path, default=Path('models/sensevoice-small'))
    parser.add_argument('--original', action='store_true', help='fetch conversion inputs from Hugging Face instead')
    parser.add_argument('--sample', action='store_true', help='also fetch the upstream Chinese sample and create zh.wav')
    args = parser.parse_args()
    args.dir.mkdir(exist_ok=True, parents=True)
    base, files = (UPSTREAM, ORIGINAL) if args.original else (MODEL, READY)
    for name, sha in files.items():
        source = 'chn_jpn_yue_eng_ko_spectok.bpe.model' if name == 'bpe.model' else name
        fetch(args.dir / name, base + source, sha)
    if args.sample:
        import soundfile as sf
        mp3 = args.dir / 'zh.mp3'
        fetch(mp3, UPSTREAM + 'example/zh.mp3', '0e64de19e4ff9a02e682955c9112f32d2317cfdbb5bc2f3504664044c993f195')
        samples, rate = sf.read(mp3)
        sf.write(args.dir / 'zh.wav', samples, rate, subtype='PCM_16')


if __name__ == '__main__':
    main()
