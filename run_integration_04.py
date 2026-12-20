"""I-04 diagnostic language corpus; no real corpus or pretrained checkpoint bundled."""
import argparse,json,sys,time,tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced,differences
from ziwago.app import tokenizer
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.scco import AdaptiveConfig,AdaptiveMesh,save_memory,load_memory
from ziwago.scco.core import Config,Edge
from ziwago.scco.shadow_bridge import ShadowMesh,local_actuation_from_host
from ziwago.scco.language_probe import TemporalProbe,fit_linear,metrics

SUBJECTS=('cat','cats','dog','dogs','bird','birds','horse','horses')
OBJECTS=('tree','trees','house','houses','river','rivers','car','cars')
TARGETS=('is','are')
WORDS=SUBJECTS+OBJECTS+('near',)+TARGETS

def assets(path):
    path.mkdir(parents=True,exist_ok=True)
    v={s:i for i,s in enumerate(tokenizer._GPT2_BYTE_ENCODER.values())}
    for word in WORDS:v['Ġ'+word]=len(v)
    (path/'vocab.json').write_text(json.dumps(v,ensure_ascii=False),encoding='utf8')
    (path/'merges.txt').write_text('#version: 0.2\n')
    return v

def split(seed):
    # Pair-level holdout; each subject and each distractor occurs in both splits.
    # Both classes balanced per distractor; no target leakage via last noun.
    rng=np.random.default_rng(seed+100)
    a=[];b=[]
    for i,sub in enumerate(SUBJECTS):
        for j,obj in enumerate(OBJECTS):
            row=(sub,obj,i%2)
            (a if (i//2+j)%2==0 else b).append(row)
    for x in (a,b):rng.shuffle(x)
    cal=a.copy();rng.shuffle(cal)
    return dict(calibration=cal,train=a,test=b)

def run(seed,width=64,zones=3,*,reset_phases=False):
    t0=time.perf_counter(); v=assets(ROOT/'results/i04_tokenizer'); vp=ROOT/'results/i04_tokenizer/vocab.json';mp=ROOT/'results/i04_tokenizer/merges.txt'
    tokenizer._init_bpe_worker(str(vp),str(mp))
    def host():
        c=reduced(seed,zones,width); c.learning_enabled=False
        c.vsa_encoder=CompositionalVSABPEEncoder(str(vp),str(mp),n_base=len(v),seed=seed);c._vec64_cache={}
        c._id_to_token_raw={i:s for s,i in v.items()}
        return c
    c=host()
    data=split(seed); tokenids=[v['Ġ'+w] for w in TARGETS]
    cfg=Config(zones=zones,sources_per_zone=width,populations=width)
    a=AdaptiveConfig(level1=width//8,level2=width//16,candidate_limit=512,selection='predictive',sketch_bins=2048)
    def edges(n):return [Edge(z*width+i,i,1.35) for z in range(zones) for i in range(n)]
    def meshes():
        return (ShadowMesh(cfg,edges(width),stream_ids=('organism',),start_tick=1), AdaptiveMesh(cfg,edges(width-a.level1-a.level2),adaptive=a,stream_ids=('organism',),start_tick=1))
    fixed,adaptive=meshes()
    samples={}; phase_counts=Counter(); capture={k:[] for k in ('ticks','spikes','zone_state','host','fixed','adaptive')};graph_train=None
    for phase,rows in data.items():
        if reset_phases and phase!='calibration':
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'memory.json';save_memory(adaptive,path)
                c=host();fixed,adaptive=meshes();load_memory(adaptive,path)
        samples[phase]=[]
        for sub,obj,y in rows:
            # Three actual tokenizer pieces; target word is never presented to host.
            text=f'{sub} near {obj}'; ids=c.encode_text(text)
            assert ids==[v['Ġ'+sub],v['Ġnear'],v['Ġ'+obj]]
            streams={k:[] for k in ('host','fixed','adaptive')}; ticks=[]; vecs=[]
            for i in ids:
                x=F.normalize(c.get_vec64(i),dim=0);vecs.append(x.numpy().copy())
                out=c.life.present(c,x,plastic_override=False)
                for f in out.zone_event_frames:
                    tick=int(f.tick_id);snap=f.chemistry
                    assert tick==snap.tick_id==fixed.next_tick==adaptive.next_tick
                    act=local_actuation_from_host(snap);sp=f.spikes_by_zone.detach().cpu().numpy().copy()
                    h=f.mesh_activity.detach().cpu().numpy()[0].copy()
                    b=fixed.step(sp,act,stream_ids=('organism',)).activity[0].copy()
                    d=adaptive.step(sp,act,stream_ids=('organism',),learn=phase=='calibration').activity[0].copy()
                    ticks.append(tick);phase_counts[str(snap.phase)]+=1
                    for name,val in zip(streams,(h,b,d)):streams[name].append(val)
                    for name,val in zip(capture,(tick,sp,snap.zone_state.detach().cpu().numpy().copy(),h,b,d)):capture[name].append(val)
            samples[phase].append(dict(text=text,ids=ids,target=y,ticks=np.array(ticks),vectors=np.stack(vecs),**{k:np.stack(x) for k,x in streams.items()}))
        if phase=='calibration':graph_train=adaptive.graph_digest()
        else:assert adaptive.graph_digest()==graph_train
        print(seed,phase,'ticks',c.chemistry.tick,'phase',dict(phase_counts),'graph',len(adaptive.graph()[0]),flush=True)
    # Verify host is not used by probe: features/fit do not run life or change host.
    before=c.export_runtime_state()
    results={}; probes={}
    for mode in ('host','fixed','adaptive','adaptive_base'):
        for window in ('prefix','last','mean'):
            probe=TemporalProbe(width,tokenids,seed=seed+19)
            def feature(row,reverse=False):
                x=row['adaptive' if mode=='adaptive_base' else mode].copy();t=row['ticks']
                if mode=='adaptive_base':x[:,adaptive.base_width:]=0
                if window=='last':x=x[-4:];t=t[-4:]
                return probe.features(x,t,binary=mode!='host',mode='reverse' if reverse else 'mean' if window=='mean' else 'ordered')
            tr=torch.stack([feature(r) for r in samples['train']]);te=torch.stack([feature(r) for r in samples['test']]);yt=[r['target'] for r in samples['train']];ye=[r['target'] for r in samples['test']]
            probe.fit(tr,[tokenids[i] for i in yt]);pred=probe.logits(te);name=mode+'_'+window
            results[name]=dict(train=metrics(probe.logits(tr),yt),test=metrics(pred,ye),nonzero_train=int((tr.norm(dim=1)>0).sum()),nonzero_test=int((te.norm(dim=1)>0).sum()))
            if window=='prefix':results[name]['reversed_test']=metrics(probe.logits(torch.stack([feature(r,True) for r in samples['test']])),ye)
            probes[name]=probe.weights.numpy()
    for window in ('prefix','last'):
        def raw(r):return torch.from_numpy(r['vectors'].reshape(-1) if window=='prefix' else r['vectors'][-1])
        tr=torch.stack([raw(r) for r in samples['train']]);te=torch.stack([raw(r) for r in samples['test']]);yt=[r['target'] for r in samples['train']];ye=[r['target'] for r in samples['test']]
        w=fit_linear(tr,yt,2);results['vsa_'+window]=dict(train=metrics(tr@w,yt),test=metrics(te@w,ye))
    assert not differences(before,c.export_runtime_state())
    assert set(r['text'] for r in samples['train']).isdisjoint(r['text'] for r in samples['test'])
    p=ROOT/'results'/f'i04_language_{"reset_" if reset_phases else ""}seed{seed}.npz'
    meta=dict(schema=1,reset_phases=reset_phases,seed=seed,width=width,zones=zones,token_ids=tokenids,adaptive=dict(a.__dict__),graph=adaptive.graph(),graph_digest=graph_train,rows=[dict(phase=phase,text=r['text'],ids=r['ids'],target=r['target'],first_tick=int(r['ticks'][0]),last_tick=int(r['ticks'][-1])) for phase,rs in samples.items() for r in rs])
    np.savez_compressed(p,metadata=np.array(json.dumps(meta,allow_nan=False)),**{k:np.stack(v) for k,v in capture.items()},**{'head_'+k:v for k,v in probes.items()})
    return dict(seed=seed,width=width,zones=zones,counts={k:len(v) for k,v in samples.items()},ticks=len(capture['ticks']),host_final_tick=c.chemistry.tick,reset_phases=reset_phases,phases=dict(phase_counts),graph=adaptive.graph(),graph_digest=graph_train,host_unchanged_by_probe=True,results=results,trace=p.name,seconds=time.perf_counter()-t0)

if __name__=='__main__':
    torch.set_num_threads(1);parser=argparse.ArgumentParser();parser.add_argument('--seeds',type=int,nargs='+',default=[211,307,401]);parser.add_argument('--width',type=int,default=64);parser.add_argument('--reset-phases',action='store_true');args=parser.parse_args()
    rows=[]
    for seed in args.seeds:
        r=run(seed,args.width,reset_phases=args.reset_phases);rows.append(r);print('RESULT',seed,{k:round(v['test']['accuracy'],3) for k,v in r['results'].items()},flush=True)
    (ROOT/'results'/('reset_04.json' if args.reset_phases else 'integration_04.json')).write_text(json.dumps(dict(runs=rows,notes='Synthetic number agreement, local diagnostic token assets, reduced CPU host; fixed VSA and temporal encoder, separate linear heads, no original host learning or target input. All modes see identical recorded frames; no production decoder replacement.'),indent=2,allow_nan=False))
