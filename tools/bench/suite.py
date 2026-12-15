"""Measure configurations in separate processes. Run from workspace root."""
import itertools, json, os, pathlib, subprocess, sys, time
import psutil

out = pathlib.Path(os.getenv("SVK_RESULTS", "scratch/results"))
out.mkdir(exist_ok=True,parents=True)
exe = 'target/release/sensevkoice'+('.exe' if os.name=='nt' else '')
devices = json.loads(subprocess.check_output([exe,'devices','--json']))
(out/'devices.json').write_text(json.dumps(devices,indent=2))
configs = [('cpu',['--backend','cpu','--threads','4'])]
for d in devices:
    for dtype in ['fp32','fp16'] if d['fp16'] else ['fp32']:
        configs.append((f"gpu{d['index']}-{dtype}",['--backend','vulkan','--device',str(d['index']),'--precision',dtype]))
    if d['vendor_id']==0x8086 and d['fp16'] and d['subgroups']:
        configs.append((f"gpu{d['index']}-mixed",['--backend','vulkan','--device',str(d['index']),'--precision','fp16','--intel-int8']))
configs.extend([('sherpa4',None),('sherpa8',None)])
for (name,opts),sec in itertools.product(configs,(5,10)):
    key = f'{name}-{sec}'
    if sys.argv[1:] and key not in sys.argv[1:]:
        continue
    print(key,flush=True)
    wav = f'scratch/{sec}.wav'
    args = ([exe,'benchmark','--json','--input',wav,*opts] if opts else
            [sys.executable,'tools/bench/sherpa.py',wav,name[-1]])
    peak = 0
    with (out/f'{key}.err').open('wb') as err, (out/f'{key}.out').open('wb') as stdout:
        with subprocess.Popen(args,stdout=stdout,stderr=err) as p:
            proc = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    mem = proc.memory_info()
                    peak = max(peak,getattr(mem,'peak_wset',mem.rss))
                except psutil.NoSuchProcess:
                    break
                time.sleep(.05)
    if p.returncode:
        print(key, 'failed',p.returncode,flush=True)
        continue
    result = json.loads((out/f'{key}.out').read_bytes())
    result['sampled_peak_rss_bytes'] = peak
    (out/f'{key}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(result['inference'],flush=True)
