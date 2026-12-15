"""Alternate two local builds on a single Vulkan device without purging caches."""
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('before')
parser.add_argument('after')
parser.add_argument('output', type=Path)
parser.add_argument('--device', default='NVIDIA')
parser.add_argument('--precision', default='fp16')
parser.add_argument('--input', default='scratch/5.wav')
parser.add_argument('--pairs', type=int, default=3)
parser.add_argument('--intel-int8',action='store_true')
args = parser.parse_args()
with args.output.open('x',encoding='utf-8') as stream:
    for pair in range(args.pairs):
        builds = [('before',args.before),('after',args.after)]
        for label, exe in builds[::(-1 if pair%2 else 1)]:
            cmd = [exe,'benchmark','--backend','vulkan','--device',args.device,
                   '--precision',args.precision,'--input',args.input,'--warmup','5',
                   '--iterations','30','--json']
            if args.intel_int8 and label=="after": cmd.append("--intel-int8")
            data = json.loads(subprocess.check_output(cmd))
            first = data["first"]
            if args.intel_int8 and label=="after" and not first["int8_projections"]: raise RuntimeError(first)
            if first['precision'] != args.precision or first['backend'] != 'vulkan':
                raise RuntimeError(first)
            print(pair,label,data['model_load_ms'],first['inference_ms'],data['inference'],flush=True)
            print(json.dumps(dict(pair=pair,build=label,result=data),ensure_ascii=False),
                  file=stream,flush=True)
