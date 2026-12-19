"""Alternate two local builds on a single Vulkan device without purging caches."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('before')
parser.add_argument('after')
parser.add_argument('output', type=Path)
parser.add_argument('--device', default='NVIDIA')
parser.add_argument('--precision', default='fp16')
parser.add_argument('--input', default='scratch/5.wav')
parser.add_argument('--pairs', type=int, default=3)
parser.add_argument('--warmup', type=int, default=5)
parser.add_argument('--iterations', type=int, default=30)
parser.add_argument('--startup-cache', type=Path,
                    help='new root for separate before/after pipeline caches, report launch times')
parser.add_argument('--verify', action='store_true',
                    help='require stable tokens and matching recognition on the same GPU')
quant = parser.add_mutually_exclusive_group()
quant.add_argument('--intel-int8', action='store_true', help='enable Intel INT8 only on the candidate')
quant.add_argument('--both-int8', action='store_true', help='enable Intel INT8 on both builds')
args = parser.parse_args()
if args.pairs < 1 or args.warmup < 0 or not 1 <= args.iterations <= 100000:
    parser.error('require pairs >= 1, warmup >= 0 and iterations in 1..100000')
reference = None
results = {'before': [], 'after': []}
launches = {'before': [], 'after': []}
if args.startup_cache:
    args.startup_cache.mkdir(parents=True, exist_ok=False)
    for label in results:
        (args.startup_cache / label).mkdir()
with args.output.open('x',encoding='utf-8') as stream:
    for pair in range(args.pairs):
        builds = [('before',args.before),('after',args.after)]
        for label, exe in builds[::(-1 if pair%2 else 1)]:
            cmd = [exe,'benchmark','--backend','vulkan','--device',args.device,
                   '--precision',args.precision,'--input',args.input,'--warmup',str(args.warmup),
                   '--iterations',str(args.iterations),'--json']
            int8 = args.both_int8 or (args.intel_int8 and label == "after")
            if int8:
                cmd.append("--intel-int8")
            env = None
            if args.startup_cache:
                cache = (args.startup_cache / label).resolve()
                env = dict(os.environ, SVK_PIPELINE_CACHE_DIR=str(cache))
            data = json.loads(subprocess.check_output(cmd, env=env))
            first = data["first"]
            if bool(first.get("int8_projections")) != int8:
                raise RuntimeError(first)
            if first['precision'] != args.precision or first['backend'] != 'vulkan':
                raise RuntimeError(first)
            print(pair,label,data['model_load_ms'],first['inference_ms'],data['inference'],flush=True)
            print(json.dumps(dict(pair=pair,build=label,result=data),ensure_ascii=False),
                  file=stream,flush=True)
            if args.verify:
                if (data['different_token_runs'] or data.get('different_warmup_token_runs', 0)
                        or first.get('fallback_reason')):
                    raise RuntimeError(f'pair {pair} {label}: unstable tokens or fallback')
                if reference is None:
                    reference = first
                fields = ('device', 'audio_duration_ms', 'tokens', 'text', 'language', 'emotion', 'events')
                changed = [key for key in fields if first[key] != reference[key]]
                if changed:
                    raise RuntimeError(f'pair {pair} {label}: mismatch in {changed}')
            results[label].append({stage: data[stage] for stage in ('inference', 'total')})
            if args.startup_cache:
                launches[label].append(data['model_load_ms'] + first['total_ms'])

if args.startup_cache:
    a, b = launches['before'], launches['after']
    print(f'load + first transcription, empty application cache {a[0]:.3f} -> {b[0]:.3f} ms')
    if args.pairs > 1:
        print(f'load + first transcription, subsequent launches '
              f'{median(a[1:]):.3f} -> {median(b[1:]):.3f} ms '
              f'({sum(y < x for x, y in zip(a[1:], b[1:]))}/{args.pairs - 1} faster)')

for stage in ('inference', 'total'):
    for metric in ('p50_ms', 'p95_ms'):
        before = [run[stage][metric] for run in results['before']]
        after = [run[stage][metric] for run in results['after']]
        savings = [100 * (1 - b/a) for a, b in zip(before, after)]
        print(f'{stage} {metric}: medians {median(before):.3f} -> {median(after):.3f}, '
              f'median paired reduction {median(savings):+.2f}%, '
              f'faster in {sum(x > 0 for x in savings)}/{args.pairs} pairs')
