"""Render the timing table from suite.py JSON files."""
from pathlib import Path
import json
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else 'scratch/results')

print('| Backend | s | Load | First | Mean | P50 | P95 | P99 | Mean total | RTF | × | Peak RSS | Reserved | GPU encoder |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
def values(path):
    data=json.loads(path.read_bytes())
    first=data['first']
    infer=data['inference']
    pool=data.get('memory_pool') or {}
    if 'engine' in data:
        label='Sherpa INT8 '+str(data['threads'])+'T'
    elif first['backend']=='cpu':
        label='CPU FP32 '+str(data['threads'])+'T'
    else:
        label=first['device'].split('(')[0].split()[0]+' '+first['precision'].upper() + (' + INT8' if first.get('int8_projections') else '')
    return [label, int(first['audio_duration_ms']/1000),data['model_load_ms'],first['inference_ms'],
        infer['mean_ms'],infer['p50_ms'],infer['p95_ms'],infer['p99_ms'], data['total']['mean_ms'],
        f"{data['real_time_factor']:.4f}",data['speed_x'],(data.get('peak_rss') or data['sampled_peak_rss_bytes'])/2**20,
        pool['bytes_reserved']/2**20 if pool else '—',
        pool['wgsl_bytes']/2**20 if 'wgsl_bytes' in pool else '—']
for row in sorted((values(f) for f in root.glob('*-*.json')),key=lambda row:(row[1],row[0])):
    print('| '+' | '.join(f'{x:.2f}' if isinstance(x,float) else str(x) for x in row)+' |')
