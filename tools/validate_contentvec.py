"""Offline Lite RVC ContentVec performance / silence / memory checks. No devices opened."""
import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import wave
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lite_stream import LiteStream
from lite_engine import prepare, probe_audio
from live_controls import Controls, CONTENT_PROFILES
from lite_effects import VoiceChain


def memory():
    class Memory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (k, ctypes.c_size_t) for k in "peak rss p1 p2 p3 p4 p5 p6 private".split()]
    info = Memory()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(info), info.cb):
        raise ctypes.WinError()
    return [round(info.rss / 2**20, 2), round(info.private / 2**20, 2)]


def summary(seq):
    return dict(n=len(seq), median_ms=round(float(np.median(seq)),3),
                mean_ms=round(float(np.mean(seq)),3),p95_ms=round(float(np.percentile(seq,95)),3),
                over_240ms=sum(v>240 for v in seq))


def onset(audio):
    sections=audio[:audio.size//480*480].reshape(-1,480)
    rms=np.sqrt((sections**2).mean(1))
    starts=np.where(rms[825:1000]>.002)[0]
    if not len(starts):
        raise AssertionError("No signal after silence")
    return int((starts[0]+825)*10)


def read_pcm(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,48000)
        return np.frombuffer(w.readframes(w.getnframes()),'<i2').astype('f')/32768


def save_pcm(path,x):
    with wave.open(str(path),'wb') as w:
        w.setparams((1,2,48000,0,'NONE','pcm'))
        w.writeframes(np.rint(x*32767).astype('<i2').tobytes())


def run(a):
    folder=a.folder
    name=a.label
    x=read_pcm(folder/'probes.wav')
    meta=json.loads((folder/'probes.json').read_text())
    model=a.model.resolve()
    os.environ['VOICE_LITE_COMMON']=str(ROOT/'.cache/common')
    cache=folder/'cache'
    cache.mkdir(exist_ok=True)
    pitch=a.pitch
    engine,route=prepare(model,cache,mode=a.mode,block_ms=240,pitch_method=pitch,fresh=True)
    print('route',route.summary(),flush=True)
    mem_start=memory()
    data=dict(threads=route.threads, route=route.summary(), initial_memory_mib=mem_start, pitch=pitch,
              step_ms=240, full_ms=engine.window_frames*10, short_ms=engine.content.short*10,
              probe=meta["sha256"], modes={})
    y=probe_audio(engine.block_samples)
    engine.prepare_content_gpu(True)
    engine.set_content_profile('fast')
    until=time.monotonic()+40
    while True:
        smooth=engine.process(y)
        assert np.isfinite(smooth).all()
        ss=engine.content_status()
        if ss['active']=='fast':break
        if ss['error'] or time.monotonic()>until:raise RuntimeError(ss)
        time.sleep(.03)
    for _ in range(3):engine.process(y)
    data['warm_memory_mib']=memory()
    print('warm',data['warm_memory_mib'],flush=True)
    engines={}
    for mode in CONTENT_PROFILES:
        e=LiteStream(route,rate=engine.rate,block_ms=240,pitch_method=pitch,
                    **(dict(economy=True,context_ms=120,fade_ms=20) if a.mode=='eco' else {}))
        e.skip_silence=(a.mode=='eco')
        e.set_content_profile(mode)
        engines[mode]=VoiceChain(e,rvc=True)
    counters=Counter()
    class Meter:
        def __init__(self,owner):
            self.orig=owner.extract
            self.reset()
        def reset(self):self.ms=0;self.kind='idle'
        def __call__(self, audio, runner, full):
            before=counters['short']
            t0=time.perf_counter_ns()
            f=self.orig(audio,runner,full)
            self.ms=(time.perf_counter_ns()-t0)*1e-6
            self.kind='short' if counters['short']>before else 'full'
            return f
    saved_short=route.short_content
    def short(audio):
        counters['short']+=1
        return saved_short(audio)
    route.short_content=short
    stats={}
    for k,chain in engines.items():
        m=Meter(chain.engine.content)
        chain.engine.content.extract=m
        stats[k]=dict(ct=[], elapsed=[],cpu_ns=0,output=[],lengths=Counter(),meter=m)
    ctl=Controls(pitch=10,formant=-.8,low_ratio=1.2)
    blocks=x.reshape(-1,engine.block_samples)
    names=list(engines)
    for i,block in enumerate(blocks):
        pos=i%len(names)
        for k in names[pos:]+names[:pos]:
            row=stats[k]
            meter=row['meter']
            meter.reset()
            p=time.process_time_ns()
            t=time.perf_counter_ns()
            out=engines[k].process(block,ctl)
            elapsed=(time.perf_counter_ns()-t)*1e-6
            c=time.process_time_ns()-p
            if not np.isfinite(out).all():raise RuntimeError(k)
            assert engines[k].engine.content_status()['active']==k
            row['output'].append(out)
            row['lengths'][meter.kind]+=1
            if meter.kind!='idle':
                row['elapsed'].append(elapsed)
                row['ct'].append(meter.ms)
                row['cpu_ns']+=c
        f=engines["original"].engine._f0
        assert all(np.array_equal(f,chain.engine._f0) for chain in engines.values())
        if i%20==19:print('block',i+1,flush=True)
    for k,row in stats.items():
        out=np.concatenate(row['output'])
        save_pcm(folder/(name+'_'+k+'.wav'),out)
        rms={segment:float(np.sqrt(np.mean(out[round(lo*48000):round(hi*48000)]**2))) for segment,(lo,hi) in meta['windows_seconds'].items()}
        assert min(rms.values())>1e-6
        data['modes'][k]=dict(content=summary(row['ct']),total=summary(row['elapsed']),
                               cpu_ms_per_active_block=round(row['cpu_ns']*1e-6/len(row['ct']),2),
                               calls=dict(row['lengths']),resume_ms=onset(out),rms=rms)
        print(k,data['modes'][k],flush=True)
    data['end_memory_mib']=memory()
    data['verified_pitch_equal']=True
    data['end_route']=route.summary()
    path=folder/(name+'.json')
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    if not a.soak:return
    e=engines['original'].engine
    coverage=Counter()
    mem=[]
    start=time.monotonic()
    i=0
    while time.monotonic()-start < a.soak:
        if i%25==0:e.set_content_profile(names[i//25%len(names)])
        b=blocks[i%len(blocks)]
        if i%251==250:e.reset()
        z=e.process(b,10,-.8)
        assert np.isfinite(z).all() and not e.content_status()['error']
        coverage[e.content_status()['active']]+=1
        if not mem or time.monotonic()-start>=mem[-1][0]+10:
            mem.append([round(time.monotonic()-start,2),*memory()])
            print('memory',mem[-1],flush=True)
        i+=1
    data['soak']=dict(seconds=round(time.monotonic()-start,2),coverage=dict(coverage),
                      memory_seconds_rss_private_mib=mem,final_mib=memory(),blocks=i)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    print('done',i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True,help='Prepared v2 .enc.onnx path')
    p.add_argument('--folder',required=True,type=Path,help='Local directory with probes.wav and probes.json')
    p.add_argument('--mode',default='eco')
    p.add_argument('--label',default='lite')
    p.add_argument('--pitch',default='rmvpe')
    p.add_argument('--soak',type=int,default=0)
    run(p.parse_args())
