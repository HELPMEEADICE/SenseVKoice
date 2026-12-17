"""Compare the five upstream examples on CPU and an explicitly selected GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument('--device',required=True)
parser.add_argument('--intel-int8',action='store_true')
parser.add_argument('--verify', action='store_true',
                    help='fail on GPU fallback or recognition differences from CPU')
args = parser.parse_args()
failures = []
samples = {
    'zh': '0e64de19e4ff9a02e682955c9112f32d2317cfdbb5bc2f3504664044c993f195',
    'en': 'f10378336a4e584f3f63799e62f99d5add3c2a401b51d3abe7d3a3a82f255ada',
    'ja': '496dbc43b289e1d0d0cb916df9737450bca56acd8aaca046a7a2472363b1be53',
    'ko': '8612f62db8319a6cb4ab4b1d2039bfc32f174f89611889ddafdeb5c0a6070b5f',
    'yue':'5098eebc13530a66e4eac1f30d3246e65c9cfc4e096665f9d395aca8eff0d181',
}
base='https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/'
root = Path('scratch')
root.mkdir(exist_ok=True)
for lang,sha in samples.items():
    mp3=root/f'{lang}.mp3'
    if not mp3.exists():
        subprocess.run(['curl','-fsSL',base+mp3.name,'-o',mp3],check=True)
    if hashlib.sha256(mp3.read_bytes()).hexdigest()!=sha:
        raise ValueError(mp3)
    wav=mp3.with_suffix('.wav')
    x,s=sf.read(mp3)
    sf.write(wav,x,s,subtype='PCM_16')
    for mode in ['auto',lang]:
        cmd=['target/release/sensevkoice','transcribe',str(wav),'--json','--language',mode]
        cpu=json.loads(subprocess.check_output(cmd+['--backend','cpu']))
        gpu=json.loads(subprocess.check_output(cmd+['--backend','vulkan','--device',args.device,'--precision','fp16']+(['--intel-int8'] if args.intel_int8 else [])))
        if not gpu['text'] or gpu['backend']!='vulkan' or gpu['precision']!='fp16':
            raise RuntimeError(gpu)
        print(json.dumps(dict(clip=lang,mode=mode,detected=gpu['language'],cpu=cpu['text'],gpu=gpu['text'],
                              matched=cpu['tokens']==gpu['tokens']),ensure_ascii=False),flush=True)
        if args.verify:
            fields = ('tokens', 'text', 'language', 'emotion', 'events')
            changed = [key for key in fields if cpu[key] != gpu[key]]
            if gpu.get('fallback_reason'):
                changed.append('fallback')
            if changed:
                failures.append(f'{lang}/{mode}: {", ".join(changed)}')
if failures:
    raise SystemExit('\n'.join(failures))
