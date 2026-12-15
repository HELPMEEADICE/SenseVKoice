"""Isolated INT8 comparison (run once per input and thread count)."""
import sherpa_onnx as so, soundfile as sf, sys, psutil, json, statistics, math
from time import perf_counter as now
threads = int(sys.argv[2])
start = now()
r = so.OfflineRecognizer.from_sense_voice(model='scratch/model.int8.onnx',tokens='scratch/tokens.txt',num_threads=threads,use_itn=True,provider='cpu')
load = (now()-start)*1000
def run():
    t = now()
    pcm,s = sf.read(sys.argv[1], dtype='float32')
    stream = r.create_stream()
    stream.accept_waveform(s,pcm)
    t1 = now()
    r.decode_stream(stream)
    end = now()
    return (end-t1)*1000,(end-t)*1000,stream.result.text,len(pcm)*1000/s
first,total,text,duration=run()
for _ in range(5): run()
runs = [run() for _ in range(30)]
def stats(k):
    x=sorted(i[k] for i in runs)
    return dict(mean_ms=statistics.mean(x),p50_ms=x[14],p95_ms=x[28],p99_ms=x[29])
rtf=stats(1)['mean_ms']/duration
print(json.dumps(dict(engine='sherpa-onnx '+so.__version__,threads=threads,model_load_ms=load,first=dict(text=text,audio_duration_ms=duration,inference_ms=first,total_ms=total),inference=stats(0),total=stats(1),real_time_factor=rtf,speed_x=1/rtf,peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None),iterations=30,warmup=5)))
