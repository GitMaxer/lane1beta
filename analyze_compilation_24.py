"""Frozen calibration, factorial comparison with equal sources/edge budgets.
Diagnostic heads never see held-out labels until scoring; FEC uses fit/validation split.
"""
from capture_compilation_24 import SEEDS,ROOT,ProcessPoolExecutor
from analyze_invariant_23 import evaluate,relations,GROW,FIT
from replay_integration_06 import CFG,act
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.state_compilation import select_sources,receptor_reserve
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.language_probe import fit_linear,metrics
from dataclasses import asdict
import numpy as np,torch,json,hashlib
from functools import partial

MODES=('variance','stable','variance_reserve','stable_reserve')

def features(s,ticks,rec):
    m=RecencyBank(s.shape[1],start_tick=int(ticks[0]));a=np.stack([m.step(int(t),x) for t,x in zip(ticks,s)])
    return a,np.stack([a[e-1].reshape(-1) for _,e in rec])

def fitval(a,y):
    x=torch.tensor(a,dtype=torch.float32);end=GROW+24
    tr=x[GROW:end];mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(.1)
    z=torch.cat((((x-mu)/sd).clamp(-8,8),torch.ones(len(x),1)),1)
    w=fit_linear(z[GROW:end],y[GROW:end],3,steps=150,l2=.1)
    p=z[end:GROW+FIT]@w;t=torch.tensor(y[end:GROW+FIT]);return -p.log_softmax(1)[torch.arange(len(t)),t].numpy()

def oracle(raw,qs,zones):
    # Independent one-to-one LIF implementation with refractory state.
    v=np.zeros(raw.shape[1]);ref=np.zeros(raw.shape[1],int);outs=[]
    for x,q in zip(raw,qs):
        eligible=ref==0
        v=np.where(eligible,np.clip(.7*v+3.*x*q.release[zones],-2,4),0.)
        o=eligible&(v>=q.threshold[zones]);v[o]=0
        ref=np.maximum(0,ref-1);ref[o]=2;outs.append(o.astype(np.uint8))
    return np.stack(outs)

def analyze(seed,verify=False,historical=False):
    torch.set_num_threads(1);prefix='invariant23' if historical else 'compilation24';path=ROOT/'results'/f'{prefix}_{seed}.npz'
    with np.load(path,allow_pickle=False) as z:ticks,sp,ch,y,rec,cond,awake=[z[k] for k in ('ticks','spikes','zone_state','labels','records','conditions','awake')]
    assert np.all(np.diff(ticks)==1);freeze=int(rec[GROW-1,1]);fit_end=int(rec[GROW+FIT-1,1]);start=int(ticks[0]);zone=sp.reshape(len(sp),-1)
    qs=[act(t,z) for t,z in zip(ticks,ch)];rs=np.stack([q.release for q in qs]);reserv=[receptor_reserve(q) for q in qs];rr=np.stack([q.release for q in reserv]);plans={m:select_sources(sp[:freeze],rs[:freeze],52,mode=m) for m in ('variance','stable')}
    arrays={};results={};graphs={};scores={};stage_slices={'growth':slice(0,freeze),'fit':slice(freeze,fit_end),'test':slice(fit_end,None)}
    for name in ('zone','variance_raw','stable_raw',*MODES):
        if name=='zone':s=zone;raw=zone;r=rs.repeat(64,axis=1);src=list(range(zone.shape[1]));actual=rs
        else:
            plan=plans[name.split('_')[0]];src=list(plan.sources);raw=zone[:,src];zones=np.array(src)//64;reserve=name.endswith('_reserve');qual=reserv if reserve else qs;actual=rr if reserve else rs;r=rs[:,zones]
            if name.endswith('_raw'):s=raw
            else:
                es,pz=plan.wiring(64,64);m=ShadowMesh(CFG,es,stream_ids=('org',),start_tick=start,population_zones=pz);s=np.stack([m.step(x[:,None,:],q,stream_ids=('org',)).activity[0,:52] for x,q in zip(sp,qual)])
                assert np.array_equal(s,oracle(raw,qual,zones)),(seed,name,'oracle mismatch')
        a,feat=features(s,ticks,rec);arrays[name+'_base']=s;arrays[name+'_recency']=a
        last=np.stack([s[e-12:e].reshape(-1) for _,e in rec]);prior=np.stack([a[b-1].reshape(-1) if b else np.zeros(a.shape[1]*a.shape[2],np.uint8) for b,e in rec]);scores[name]={'last':evaluate(last,y,cond),'recency':evaluate(feat,y,cond),'prior':evaluate(prior,y,cond)}
        results[name]={k:dict(inputs=int(raw[v].sum()),outputs=int(s[v].sum()),same_tick=int((raw[v]&s[v]).sum()),without_current_source=int((s[v] & (1-raw[v])).sum()),active_ports=int(s[v].any(0).sum()),release_mean=float(actual[v].mean())) for k,v in stage_slices.items()}
        results[name]['final_windows']=dict(inputs=int(sum(raw[e-12:e].sum() for _,e in rec[GROW+FIT:])),outputs=int(sum(s[e-12:e].sum() for _,e in rec[GROW+FIT:])))
        if name not in MODES:continue
        b,g=relations(s,r**.25,ticks,freeze,'multi');arrays[name+'_relations']=b;graphs[name]=g
        rf=np.stack([b[e-12:e].any(0) for _,e in rec]);combined=np.concatenate([feat,rf],1);scores[name]['multi']=evaluate(combined,y,cond)
        vb,vc=fitval(feat,y),fitval(combined,y);delta=vb-vc;chosen=bool(delta.mean()>=.02 and (delta>1e-6).sum()>=3)
        scores[name]['fec']=evaluate(combined if chosen else feat,y,cond);results[name]['fec']=dict(chosen=chosen,validation_gain=float(delta.mean()),wins=int((delta>1e-6).sum()),validation_n=len(delta),relation_events_final=int(sum(b[e-12:e].sum() for _,e in rec[GROW+FIT:])),relations=len(g))
    digest=hashlib.sha256(json.dumps(dict(plans={k:asdict(v) for k,v in plans.items()},graphs=graphs),sort_keys=True).encode()).hexdigest()
    dst=path.with_name(f'{prefix}_{seed}_i24.npz')
    if verify:
        with np.load(dst,allow_pickle=False) as z:
            assert z['graph_digest'].item()==digest
            for k,v in arrays.items():assert np.array_equal(z[k],v),(seed,k)
    else:np.savez_compressed(dst,**arrays,graph_digest=digest)
    ret=dict(seed=seed,ticks=len(ticks),awake=int(awake.sum()),calibration_ticks=freeze,fit_ticks=fit_end-freeze,test_ticks=len(ticks)-fit_end,plans={k:asdict(v) for k,v in plans.items()},graph_digest=digest,graphs=graphs,scores=scores,expression=results,arrays=len(arrays),oracle_frames=len(ticks)*len(MODES),release_by_stage={k:dict(original=float(rs[v].mean()),reserve=float(rr[v].mean()),amplified_zone_ticks=int((rr[v]>rs[v]).sum())) for k,v in stage_slices.items()},source_overlap=len(set(plans['variance'].sources)&set(plans['stable'].sources)),train_majority_correct=int((y[GROW+FIT:]==np.bincount(y[GROW:GROW+FIT],minlength=3).argmax()).sum()))
    print(seed, {k:(v['recency']['correct'],v.get('multi',{}).get('correct'),results[k]['test']['outputs']) for k,v in scores.items()},flush=True);return ret

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--historical',action='store_true');a=p.parse_args();seeds=(4603,4703,4801) if a.historical else SEEDS
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(partial(analyze,verify=a.verify,historical=a.historical),seeds))
    (ROOT/'results'/('historical_24.json' if a.historical else 'verify_24.json' if a.verify else 'compilation_24.json')).write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
