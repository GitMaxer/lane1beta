"""I-02: actual reduced host, exact paired comparisons, offline budget sensitivity."""
import sys,json,time,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent/'tests'))
from test_scco_integration import reduced,differences
from test_adaptive_integration import mesh,train,tick,silence
from ziwago.scco import ShadowSession,AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import local_actuation_from_host
from ziwago.scco.replay import replay_trace
from ziwago.cortex.spiking_language import SpikingLanguageLoop
ROOT=Path(__file__).parent

def run_host(seed,z,p,n,adaptive):
    c=reduced(seed,z,p);s=ShadowSession(c,capacity=n,capture_inputs=True,adaptive=adaptive) if adaptive else None
    g=torch.Generator().manual_seed(seed+10000);hist=[];training=0;start=time.perf_counter()
    for i in range(n):
        if i==n//3:c.life.training_active=True
        if i==2*n//3:c.chemistry.request_sleep()
        hist.append(c.step(torch.randn(64,generator=g),scco_shadow=s));training+=int(c.life.training_active and c.life.last_tick['plasticity_gate']>0)
    elapsed=time.perf_counter()-start;snap=c.export_runtime_state();r=dict(seconds=elapsed,training_gate_open_ticks=training)
    if s:
        assert s.enabled,s.error
        path=ROOT/'results'/f'adaptive_trace_seed{seed}.npz';s.export_trace(path);r['replay']=replay_trace(path);assert r['replay']['exact']
        r['shadow']=s.report();dec=SpikingLanguageLoop(c.moe_cortex,seed=seed+19)
        frames=tuple(SimpleNamespace(tick_id=f.tick_id,mesh_activity=torch.tensor(f.activity.copy(),dtype=torch.float32)) for f in list(s.frames)[-32:])
        feat=dec.cortical_features(SimpleNamespace(zone_event_frames=frames))
        r['decoder_shape_check']=dict(feature_dim=int(feat.numel()),finite=bool(torch.isfinite(feat).all()),ordered_ticks=tuple(dec.last_mesh_vector_tick_ids)==tuple(f.tick_id for f in list(s.frames)[-32:]),host_unchanged=not differences(snap,c.export_runtime_state()))
        assert all(r['decoder_shape_check'][k] for k in ('finite','ordered_ticks','host_unchanged'))
    return snap,hist,r

def offline(path,a):
    with np.load(path,allow_pickle=False) as d:
        meta=json.loads(str(d['metadata'].item()));cfg=Config(**meta['config']);width=cfg.populations-a.level1-a.level2
        m=AdaptiveMesh(cfg,[Edge(i*cfg.sources_per_zone+j,j,1.35) for i in range(cfg.zones) for j in range(width)],adaptive=a,stream_ids=('organism',),start_tick=int(d['ticks'][0]));t0=time.perf_counter()
        for i,t in enumerate(d['ticks']):m.step(d['spikes'][i],local_actuation_from_host(SimpleNamespace(tick_id=int(t),zone_state=d['zone_state'][i])),stream_ids=('organism',))
        return dict(seconds=time.perf_counter()-t0,**m.report())

def temporal():
    results=[]
    for name,opts in [('full',{}),('no_tdr',{'tdr':False}),('no_hierarchy',{'hierarchy':False}),('no_growth',{'grow':False})]:
        m=mesh(**opts);train(m);silence(m,40);g=m.graph()[0];target=next((x['slot'] for x in g if x['level']==1 and x['pair']==[6,7]),None)
        cases=[]
        for gap in (1,2,3):
            for order in ('forward','reverse','first_only','second_only'):
                c=copy.deepcopy(m);seq={'forward':[0,1,2,3],'reverse':[2,3,0,1],'first_only':[0,1],'second_only':[2,3]}[order];hits=0
                for i,x in enumerate(seq):
                    f=tick(c,x,learn=False);hits+=int(target is not None and f[target])
                    for _ in range((gap-1) if i%2==0 else 6):
                        f=tick(c,learn=False);hits+=int(target is not None and f[target])
                for _ in range(4):
                    f=tick(c,learn=False);hits+=int(target is not None and f[target])
                expected=order=='forward';cases.append(dict(gap=gap,order=order,hits=hits,expected=expected,correct=bool(hits)==expected))
        pos=[r for r in cases if r['expected']];neg=[r for r in cases if not r['expected']];results.append(dict(mode=name,graph=g,positive_rate=sum(r['correct'] for r in pos)/len(pos),negative_rate=sum(r['correct'] for r in neg)/len(neg),balanced_accuracy=.5*(sum(r['correct'] for r in pos)/len(pos)+sum(r['correct'] for r in neg)/len(neg)),cases=cases))
    return results

if __name__=='__main__':
    rows=[];sens=[]
    for seed,z,p in [(11,3,64),(42,4,128),(73,4,256)]:
        a=AdaptiveConfig(level1=p//8,level2=p//16,candidate_limit=512)
        sa,ta,ra=run_host(seed,z,p,200,None);sb,tb,rb=run_host(seed,z,p,200,a)
        assert not differences(sa,sb) and not differences(ta,tb)
        row=dict(seed=seed,zones=z,populations=p,ticks=200,host_runtime_tree_exact=True,host_telemetry_exact=True,baseline=ra,adaptive=rb);rows.append(row)
        print(seed,rb['shadow']['adaptive']['streams'],flush=True)
        path=ROOT/'results'/f'trace_seed{seed}.npz'
        for cap in (128,512,2048):
            cfg=AdaptiveConfig(level1=p//8,level2=p//16,candidate_limit=cap);r=offline(path,cfg);sens.append(dict(seed=seed,capacity=cap,**r));print('offline',seed,cap,r['streams'],flush=True)
    r=dict(paired_ticks=600,host_ticks=1200,experiments=rows,offline_capacity_sweep=sens,temporal=temporal(),notes='Reduced CPU actual driver with synthetic stimuli. No training of host actions or language. 512 candidate cap chosen after pilot seed42; sweep is descriptive, not held-out tuning. Synthetic temporal cases are deterministic, not independent seeds.')
    (ROOT/'results/integration_02.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
    print('temporal',[(x['mode'],x['balanced_accuracy']) for x in r['temporal']])
