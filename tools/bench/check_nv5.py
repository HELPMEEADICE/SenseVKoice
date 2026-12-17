"""Check sustained NVIDIA latency and recognition parity in a paired.py JSONL."""
import argparse
import json
from pathlib import Path

from tails import analyze


def check(path, pairs, iterations):
    reference = None
    pooled = {'before': [], 'after': []}
    passed = True
    with path.open(encoding='utf-8-sig') as stream:
        for pair in range(pairs):
            order = ('before', 'after') if pair % 2 == 0 else ('after', 'before')
            for label in order:
                name = f'pair {pair} {label}'
                line = stream.readline()
                if not line:
                    raise ValueError(f'missing {name}')
                row = json.loads(line)
                if (row['pair'], row['build']) != (pair, label):
                    raise ValueError(f'expected {name}')
                run = row['result']
                first = run['first']
                if (run['iterations'] != iterations or run['warmup'] < 1
                        or first['audio_duration_ms'] != 5000 or first['backend'] != 'vulkan'
                        or 'NVIDIA' not in first['device'] or first['precision'] != 'fp16'
                        or first['fallback_reason'] or run['different_token_runs']
                        or not first['tokens'] or not first['text'] or not run.get('samples_ms')):
                    raise ValueError(f'{name}: invalid configuration, fallback or unstable tokens')
                fields = ('device', 'tokens', 'text', 'language', 'emotion', 'events')
                signature = {key: first[key] for key in fields}
                signature['warmup'] = run['warmup']
                if reference is None:
                    reference = signature
                if signature != reference:
                    changed = [key for key in signature if signature[key] != reference[key]]
                    raise ValueError(f'{name}: mismatch in {changed}')
                stats = analyze(run, 'total', 20)
                times = run['samples_ms']['total']
                pooled[label].extend(times)
                hits = stats['under_target']
                print(f"{name}: total P95 {stats['p95_ms']:.4f} ms, <20 ms {hits}/{iterations}")
                if label == 'after' and hits * 100 < iterations * 95:
                    passed = False
        if stream.read().strip():
            raise ValueError('unexpected extra runs, check --pairs')
    for label, times in pooled.items():
        times.sort()
        p50, p95, p99 = [times[(len(times)*q + 99)//100 - 1] for q in (50, 95, 99)]
        print(f'{label} pooled n={len(times)} total P50/P95/P99 ms: '
              f'{p50:.4f}/{p95:.4f}/{p99:.4f}')
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--pairs', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=200)
    args = parser.parse_args()
    if args.pairs < 2 or args.iterations < 20:
        parser.error('use at least two pairs and 20 iterations per process')
    if not check(args.path, args.pairs, args.iterations):
        raise SystemExit('At least one candidate process had total P95 >= 20 ms')
