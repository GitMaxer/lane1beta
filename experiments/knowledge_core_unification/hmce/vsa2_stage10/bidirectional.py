"""Actual HKB -> physical dendrites/MESH -> candidate HKB read.
The externally annotated fit fields train a diagnostic linear readout only.
No candidate becomes a fact, no hidden target at held stimulation.
"""
import json,random
import numpy as np
import torch
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.event_credit import scope
from ..vsa2_stage8.physical import counts,serial
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from ziwago.organism.trainer_handoff import data_sha256
from .factors import NAMES,AXES,field,combine,retrieve,equal

def run(c,data,mem,selected,seed,fp):
    # Predeclared arm priority, select by admission not correctness.
    cand=[x for x in selected if x[0]=='hybrid-local']
    if not cand:cand=[x for x in selected if x[0]=='lexical-local']
    candidate_n=len(cand)
    chosen=cand[:2]
    # External reference is always a separate lane; never a model admission.
    refs=[]
    for g,part,t,fs,s,e,v in data:
        if part!='held':continue
        f=combine([retrieve(mem,p,f) for p,f in zip(NAMES,fs)])
        if f is not None:refs.append(('observed_reference',g,s,f,combine(fs)))
        if len(refs)==2:break
    chosen+=refs
    if not chosen:return dict(status='no_qualified_reference_or_candidate',physical_ticks=0)
    # Fit cohort only, choose earliest coverage-maximizing 6 fields; no held data.
    fitall=[x for x in data if x[1]=='fit'];fit=[];covered=set()
    for _ in range(6):
        x=max((x for x in fitall if x[0] not in {d[0] for d in fit}),key=lambda d:len({(i,f.rows[0][0]) for i,f in enumerate(d[3])}-covered))
        fit.append(x);covered.update((i,f.rows[0][0]) for i,f in enumerate(x[3]))
    assert len(covered)==sum(map(len,AXES))
    readonly(c);base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}));pin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();python_rng=random.getstate();start=clock(c)
    def reset():
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(python_rng);assert digest()==pin and clock(c)==start
    ticks=0
    def trial(s,f,arm,id):
        nonlocal ticks
        reset();q=np.array(s.stock,dtype=float,copy=True)
        if arm=='stock':x=q
        else:
            z=code(f)
            if arm=='gram_sham':
                R,_,_=compile_sham(q.reshape(1,64),seed+103)
                x=interact(q,R@z,.35)
                assert abs(float(x@q-interact(q,z,.35)@q))<1e-8
            else:x=interact(q,z,.35)
        with scope(c,'stock') as es:
            for _ in range(4):c._single_tick_cortical_step(torch.as_tensor(x,dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
        assert len(es)==4 and clock(c)==(start[0]+4,start[1]+4);ticks+=4
        branches=[d['branch'].detach().cpu().numpy() for e in es for d in e['dend']]
        dend=np.concatenate([d.ravel() for d in branches]);mesh=np.concatenate([e['mesh'].cpu().numpy().ravel() for e in es]);spike=np.concatenate([e['spikes'].cpu().numpy().ravel() for e in es])
        fp.write(json.dumps(dict(seed=seed,track='bidirectional_native',arm=arm,group=id,events=es,summary=counts(es)),default=serial,allow_nan=False)+'\n');fp.flush()
        return dict(dendrite=dend,mesh=mesh,spikes=spike,**{f'D{i+1}':np.concatenate([d[...,i].ravel() for d in branches]) for i in range(7)})
    x=[];y=[]
    for g,_,_,fs,s,_,_ in fit:
        ff=combine([retrieve(mem,p,f) for p,f in zip(NAMES,fs)]);assert ff is not None
        x.append(trial(s,ff,'fit',g));y.append([AXES[i].index(f.rows[0][0]) for i,f in enumerate(fs)])
    modes=('dendrite','mesh','spikes','combined',*(f'D{i+1}' for i in range(7)))
    def vector(a,mode):return np.concatenate([a[k] for k in ('dendrite','mesh','spikes')]) if mode=='combined' else a[mode]
    models={}
    for mode in modes:
        a=np.stack([vector(z,mode) for z in x]);center=a.mean(0);a=a-center
        scale=max(float(np.linalg.norm(a,axis=1).mean()),1e-8);a/=scale
        models[mode]=(center,scale,a,[np.linalg.solve(a@a.T+.5*np.eye(len(a)),np.eye(len(AXES[i]))[np.array(y)[:,i]]) for i in range(4)])
    def predict(a,mode):
        center,scale,x,coef=models[mode];xq=x@((vector(a,mode)-center)/scale)
        out=[]
        for m in coef:
            z=xq@m;order=np.argsort(z);j=int(order[-1]);out.append((j,float(z[j]),float(z[j]-z[order[-2]])))
        return out
    # Distinct physical calibration sources, including two vague stock inputs.
    cal=[];cover=set();calall=[d for d in data if d[1]=='cal'];items=[]
    for _ in range(4):
        d=max((d for d in calall if d[0] not in {x[0] for x in items}),key=lambda t:len({(i,f.rows[0][0]) for i,f in enumerate(t[3])}-cover))
        items.append(d);cover.update((i,f.rows[0][0]) for i,f in enumerate(d[3]))
    for g,_,_,fs,s,_,_ in items:
        f=combine([retrieve(mem,p,f) for p,f in zip(NAMES,fs)])
        cal.append((trial(s,f,'calibration_reference',g),[AXES[i].index(f.rows[0][0]) for i,f in enumerate(fs)]))
    for g,_,_,fs,s,_,_ in [d for d in data if d[1]=='cal_unknown'][:2]:
        cal.append((trial(s,None,'stock',g),[-1]*4))
    thresholds={};cal_count={}
    for mode in modes:
        xs=[(predict(a,mode),y) for a,y in cal];th=[];counts0=[]
        for i in range(4):
            q=[(p[i],y[i]) for p,y in xs];correct=[p[0]==y and p[2]>1e-6 for p,y in q];best=None
            for sc in {p[1] for (p,y),ok in zip(q,correct) if ok}:
                for ma in {p[2] for (p,y),ok in zip(q,correct) if ok}:
                    accepts=[p[1]>=sc-1e-12 and p[2]>=max(1e-6,ma-1e-12) for p,y in q]
                    if any(a and not b for a,b in zip(accepts,correct)):continue
                    value=(sum(accepts),ma,sc)
                    if best is None or value>best:best=value
            th.append(None if best is None else (best[2]-1e-12,max(1e-6,best[1]-1e-12)))
            counts0.append(0 if best is None else best[0])
        thresholds[mode]=th;cal_count[mode]=counts0
    arms={}
    for lane in ('candidate','observed_reference'):
      subset=[r for r in chosen if (r[0]=='observed_reference')==(lane=='observed_reference')]
      if not subset:continue
      for arm in ('stock','candidate','gram_sham'):
        stats={k:dict(raw=dict(factors=0,correct=0,refused=0,wrong=0),qualified=dict(factors=0,correct=0,refused=0,wrong=0)) for k in models}
        for source,g,s,f,want in subset:
            a=trial(s,f,arm,g+':'+lane)
            for mode in models:
              pr=predict(a,mode)
              for qualification in ('raw','qualified'):
                pred=[]
                for i,(j,sc,ma) in enumerate(pr):
                    threshold=thresholds[mode][i]
                    valid=ma>1e-6 and (qualification=='raw' or (threshold is not None and sc>=threshold[0] and ma>=threshold[1]))
                    pred.append(retrieve(mem,NAMES[i],field(i,j)) if valid else None)
                rr=combine(pred);stats[mode][qualification]['factors']+=sum(p is not None for p in pred)
                stats[mode][qualification]['correct' if equal(rr,want) else 'refused' if rr is None else 'wrong']+=1
                fp.write(json.dumps(dict(seed=seed,track='reverse_read',arm=arm,lane=lane,mode=mode,qualification=qualification,group=g,returned=None if rr is None else rr.rows,correct=equal(rr,want)))+'\n')
        arms[lane+':'+arm]=stats
    reset();return dict(status='measured',selected_candidates=min(2,candidate_n),selected_reference=len(refs),available=candidate_n,source_arm=cand[0][0] if cand else None,physical_ticks=ticks,fit=len(fit),calibration=len(cal),calibration_accepted=cal_count,arms=arms,rollback_exact=True,execution_permitted=False)
