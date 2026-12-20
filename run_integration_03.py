"""I-03 candidate admission and cold structural memory. Reproducible CPU experiments."""
import copy,json,time,tempfile,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from run_integration_02 import offline,ROOT
from test_scco_integration import reduced,differences
from ziwago.scco import AdaptiveConfig,AdaptiveMesh,ShadowSession,save_memory,load_memory
from ziwago.scco.core import Config,Edge
from ziwago.scco.chemistry import Actuation
from ziwago.scco.replay import replay_trace

MODES=('legacy','repeat','predictive')
TARGETS={(0,1),(2,3),(4,5)}
PILOTS=(11,42,73,101,137)
SEEDS=(211,307,401,503,601)

def synthetic(seed,mode,cap=32,bins=2048):
    rng=np.random.default_rng(seed);p=36
    a=AdaptiveConfig(level1=3,level2=1,window1=1,trace_limit=16,event_limit=16,candidate_limit=cap,support=5,selection=mode,sketch_bins=bins,min_lift=.22,min_trials=12,hierarchy=False)
    m=AdaptiveMesh(Config(zones=1,sources_per_zone=p,populations=p,membrane_decay=0,refractory_ticks=0),[Edge(i,i,1.35) for i in range(32)],adaptive=a,stream_ids=('a',))
    previous=np.zeros(3,dtype=bool);t0=time.perf_counter()
    for t in range(600):
        x=np.zeros((1,1,p),dtype=np.uint8);flags=rng.random(3)<.12;x[0,0,0:6:2]=flags;x[0,0,1:6:2]=previous;previous=flags;x[0,0,6:32]=rng.random(26)<.22
        m.step(x,Actuation(m.next_tick,*[np.ones(1)]*5),stream_ids=('a',))
    seconds=time.perf_counter()-t0
    g={tuple(r['pair']) for r in m.graph()[0]};correct=len(TARGETS&g)
    # All ordered pairs, isolated episodes from the same frozen learned state.
    # Independent of the identities of the acquired contacts.
    with m.imagined():
        def step(i=None):
            x=np.zeros((1,1,p),np.uint8)
            if i is not None:x[0,0,i]=1
            return m.step(x,Actuation(m.next_tick,*[np.ones(1)]*5),stream_ids=('a',),learn=False).activity[0]
        for _ in range(6):step()
        tp=tn=fp=fn=0
        for i in range(32):
            for j in range(32):
                if i==j:continue
                for _ in range(3):step()
                step(i);f=step(j);pred=bool(f[m.base_width:].any());label=(i,j) in TARGETS
                tp+=int(pred and label);tn+=int(not pred and not label);fp+=int(pred and not label);fn+=int(not pred and label)
    return dict(seed=seed,mode=mode,graph=m.graph(),contacts=len(g),correct_contacts=correct,precision=correct/len(g) if g else None,recall=correct/3,seconds=seconds,tp=tp,tn=tn,fp=fp,fn=fn,balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),report=m.report())

def live(seed,z,p,mode,n=200):
    c=reduced(seed,z,p);a=AdaptiveConfig(level1=p//8,level2=p//16,candidate_limit=128,selection=mode,sketch_bins=2048) if mode else None
    s=ShadowSession(c,capacity=n,capture_inputs=True,adaptive=a) if a else None
    g=torch.Generator().manual_seed(seed+10000);hist=[];t0=time.perf_counter()
    for i in range(n):
        if i==n//3:c.life.training_active=True
        if i==2*n//3:c.chemistry.request_sleep()
        hist.append(c.step(torch.randn(64,generator=g),scco_shadow=s))
    elapsed=time.perf_counter()-t0;state=c.export_runtime_state();r=dict(seconds=elapsed)
    if s:
        assert s.enabled,s.error
        path=ROOT/'results'/f'i03_trace_{seed}_{mode}.npz';s.export_trace(path);r['replay']=replay_trace(path);assert r['replay']['exact']
        r['shadow']=s.report();memory=ROOT/'results'/f'i03_memory_{seed}_{mode}.json';save_memory(s.mesh,memory)
        fresh=ShadowSession(c,adaptive=a);info=load_memory(fresh.mesh,memory);assert fresh.mesh.graph()==s.mesh.graph()
        r['memory']=dict(**info,bytes=memory.stat().st_size,exact=fresh.mesh.graph_digest()==s.mesh.graph_digest(),cold=all(e.voltage==0 and e.refractory==0 for b in fresh.mesh.banks for cs in b['contacts'] for e in cs.values()))
        assert not differences(state,c.export_runtime_state())
    return state,hist,r

if __name__=='__main__':
    torch.set_num_threads(1)
    synthetic_rows=[];offline_rows=[];live_rows=[]
    for mode in MODES:
        for seed in SEEDS:
            r=synthetic(seed,mode);synthetic_rows.append(r);print('synthetic',mode,seed,r['correct_contacts'],r['contacts'],r['balanced_accuracy'],flush=True)
    for seed,p in [(11,64),(42,128),(73,256)]:
        for cap in (128,512):
            for mode in MODES:
                a=AdaptiveConfig(level1=p//8,level2=p//16,candidate_limit=cap,selection=mode,sketch_bins=2048)
                r=offline(ROOT/'results'/f'trace_seed{seed}.npz',a);offline_rows.append(dict(seed=seed,populations=p,capacity=cap,mode=mode,**r));print('offline',seed,cap,mode,r['streams'][0]['contacts'],flush=True)
    for seed,z,p in [(211,3,64),(307,4,128),(401,4,256)]:
        state,hist,base=live(seed,z,p,None)
        for mode in ('repeat','predictive'):
            ss,hh,r=live(seed,z,p,mode)
            assert not differences(state,ss) and not differences(hist,hh)
            live_rows.append(dict(seed=seed,zones=z,populations=p,mode=mode,ticks=200,host_runtime_tree_exact=True,host_telemetry_exact=True,baseline=base,adaptive=r));print('live',seed,mode,r['shadow']['adaptive']['streams'][0]['contacts'],flush=True)
    result=dict(synthetic=synthetic_rows,offline=offline_rows,live=live_rows,notes='Synthetic held-out seeds not used in pilot tuning; pilot parameters used seeds 11,42,73,101,137. Recorded streams reused from I-01; descriptive sensitivity only. Live reduced CPU synthetic inputs with true physiological driver. Candidate sketch is additional memory, not matched-budget compression. Cold checkpoint stores long-term graph only, not physiological state.')
    (ROOT/'results/integration_03.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
