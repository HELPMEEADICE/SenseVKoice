"""Check sustained NVIDIA latency and recognition parity in a paired.py JSONL."""
import argparse
from bisect import bisect_left, insort
import json
from pathlib import Path

from tails import analyze


def worst_window(times, width):
    """Return the largest nearest-rank P95 among all consecutive windows."""
    if not 1 <= width <= len(times):
        raise ValueError('window exceeds available samples')
    rank = (95 * width + 99) // 100 - 1
    ordered = sorted(times[:width])
    worst = ordered[rank]
    for i in range(width, len(times)):
        ordered.pop(bisect_left(ordered, times[i - width]))
        insort(ordered, times[i])
        worst = max(worst, ordered[rank])
    return worst


def runs(path, pairs, iterations, sustained):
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
                if row['result']['iterations'] != iterations:
                    raise ValueError(f'{name}: wrong iteration count')
                yield name, label, row['result']
        if stream.read().strip():
            raise ValueError('unexpected extra runs, check --pairs')
    if sustained:
        yield 'sustained', 'sustained', json.loads(sustained.read_text(encoding='utf-8-sig'))


def check(path, pairs, iterations, sustained=None, window=None):
    reference = None
    pooled = {'before': [], 'after': []}
    passed = True
    for name, label, run in runs(path, pairs, iterations, sustained):
        first = run['first']
        if (run['iterations'] < 20 or run['warmup'] < 1
                or first['audio_duration_ms'] != 5000 or first['backend'] != 'vulkan'
                or 'NVIDIA' not in first['device'] or first['precision'] != 'fp16'
                or first['fallback_reason'] or run['different_token_runs']
                or run.get('different_warmup_token_runs', 0)
                or not first['tokens'] or not first['text'] or not run.get('samples_ms')):
            raise ValueError(f'{name}: invalid configuration, fallback or unstable tokens')
        fields = ('device', 'tokens', 'text', 'language', 'emotion', 'events')
        signature = {key: first[key] for key in fields}
        signature.update(warmup=run['warmup'], threads=run['threads'])
        if reference is None:
            reference = signature
        if signature != reference:
            changed = [key for key in signature if signature[key] != reference[key]]
            raise ValueError(f'{name}: mismatch in {changed}')
        stats = analyze(run, 'total', 20)
        times = run['samples_ms']['total']
        if label in pooled:
            pooled[label].extend(times)
        hits = stats['under_target']
        limit = stats['p95_ms']
        message = f"{name}: total P95 {limit:.4f} ms, <20 ms {hits}/{len(times)}"
        if window:
            worst = worst_window(times, window)
            message += f", worst {window}-run P95 {worst:.4f} ms"
            limit = max(limit, worst)
        print(message)
        if label != 'before' and (hits * 100 < len(times) * 95 or limit >= 20):
            passed = False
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
    parser.add_argument('--sustained', type=Path, help='additional candidate benchmark JSON')
    parser.add_argument('--window', type=int, help='also check every sliding window of this size')
    args = parser.parse_args()
    if args.window is not None and not 20 <= args.window <= args.iterations:
        parser.error('window must be between 20 and iterations')
    if args.pairs < 2 or args.iterations < 20:
        parser.error('use at least two pairs and 20 iterations per process')
    if not check(args.path, args.pairs, args.iterations, args.sustained, args.window):
        raise SystemExit('At least one candidate process or window had total P95 >= 20 ms')
