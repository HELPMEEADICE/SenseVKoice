"""Regression cases for the sustained NVIDIA latency gate (no GPU required)."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_nv5 import check, worst_window


class SustainedTests(unittest.TestCase):
    def test_every_window_including_last(self):
        times = [10] * 39 + [20] * 2
        self.assertEqual(worst_window(times, 20), 20)
        self.assertEqual(worst_window(times, 40), 10)
        self.assertEqual(worst_window(times, 41), 10)
        with self.assertRaises(ValueError):
            worst_window(times, 42)

    def test_burst_and_token_change(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / 'paired.jsonl'
            first = dict(device='NVIDIA', precision='fp16', backend='vulkan',
                         audio_duration_ms=5000, tokens=[1], text='test',
                         language='en', emotion='', events=[], fallback_reason=None)
            times = [10] * 40
            run = dict(first=first, iterations=40, warmup=5, threads=4, different_token_runs=0,
                       total=dict(p50_ms=10, p95_ms=10, p99_ms=10, max_ms=10),
                       samples_ms=dict(total=times, inference=times,
                                       preprocessing=[0]*40, decoding=[0]*40))
            with path.open('w', encoding='utf-8') as stream:
                for index, build in enumerate(('before', 'after', 'after', 'before')):
                    stream.write(json.dumps(dict(pair=index//2, build=build, result=run)) + '\n')
            extra = Path(tmp) / 'long.json'
            times[19:21] = [20, 20]
            run['total'].update(p99_ms=20, max_ms=20)
            extra.write_text(json.dumps(run), encoding='utf-8')
            self.assertTrue(check(path, 2, 40, extra))
            self.assertFalse(check(path, 2, 40, extra, 20))
            run['different_warmup_token_runs'] = 1
            extra.write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unstable tokens'):
                check(path, 2, 40, extra)
            run['different_warmup_token_runs'] = 0
            first['tokens'] = [2]
            extra.write_text(json.dumps(run), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'tokens'):
                check(path, 2, 40, extra)


if __name__ == '__main__':
    unittest.main()
