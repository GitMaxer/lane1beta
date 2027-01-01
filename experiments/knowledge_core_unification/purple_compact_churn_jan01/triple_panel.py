"""Adversarial but fully source-qualified fragmentation: genuine 3-neighbor need.
Pair candidates enabled, not artificially disabled. Equal unchanged raw cap.
"""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record,report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.compact_hybrid import CompactPage
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from ..purple_compact_sole_jan01.gate import initial_descriptors
from ..purple_compact_scale_jan01.gate import ScaleGate
from ..purple_compact_structure_jan01.benchmark import check
from .gate import ChurnGate
from .planner import ChurnPolicy
from .benchmark import Arm
from .world import Spec

def make(seed,n):
    rng=np.random.default_rng(seed);ids=[f'old-{i:03}'for i in range(n)];body=KnowledgeBody('triple-fragmented',ids+['new','sensor'],{'sense':('agent','patient')},deep_limit=4096);states={};places={}
    for i,w in enumerate(ids):
        c=25 if i<3 else 1+i%3;state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,c,replace=False)};place=('lab','hot'if i<3 else f'cold-{(i-3)//6:03}',7);record(body,'obs-'+w,w,state,place=place);states[w]=state;places[w]=place
    state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,25,replace=False)};place=('lab','hot',7);states['new']=state;places['new']=place
    return body,states,places

def run(seed,n=128):
    arms={};caps=[];initial={};truth=None;source=None
    for mode in ('v4','bounded2','bounded3'):
        body,states,places=make(seed,n);p0=CodecPolicy(('sense',),seed,'compact','sticky',1<<24,256<<10,128<<10);ds=initial_descriptors(body,Incidence(body),p0)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));raw=sum(raw_cost((s,),256,'hybrid')for s in ss);p=CodecPolicy(('sense',),seed,'compact','sticky',raw,256<<10,128<<10)
        g=ScaleGate(body,p,1<<30)if mode=='v4'else ChurnGate(body,p,1<<30,ChurnPolicy(absorb_triples=8 if mode=='bounded3'else 0));d=g.commit(g.prepare(g.issued,(Write(report('obs-new','red','new',states['new'],place=places['new']),None),)))
        # Force exact source-qualified worst-case fragmentation without bypassing authority.
        pages=tuple(CompactPage.capture(body,(s,),256,seed,'hybrid')for s in ss);assert all(pages);m=CompactM.assemble(body,p,d.epoch,pages);r=g.issue(m,d);assert r.current()and len(r.pages)==n
        cap=g.allocation()['combined']+8192;g.combined_budget=cap;caps.append((raw,cap));a=Arm.__new__(Arm);a.mode=mode;a.gate=g;a.stopped=None;a.build_ms=0.;arms[mode]=a;initial[mode]=dict(raw=raw,combined=g.allocation()['combined'],pages=len(r.pages),cap=cap)
    assert len(set(caps))==1;results={};spec=Spec('triple-qualify',(('write',report('obs-new','blue','new',states['new'],place=places['new']),None),),(key('new',places['new']),));keys=tuple(key(w,p)for w,p in places.items())
    for mode,a in arms.items():
        row=a.advance(spec);g=a.gate
        if source is None:source=g.owner.dumps();root=row['root'];truth={k:factual(g.owner,_probe(k)).paired for k in keys}
        else:assert g.owner.dumps()==source and row['root']==root
        if a.stopped is not None:
            print(seed,mode,'terminal',row['reason'],row['recovery_reason'],flush=True);results[mode]=row;continue
        p=q=0
        for i in range(0,len(keys),32):x,y=check(keys[i:i+32],g.issued.read_batch(keys[i:i+32]),truth);p+=x;q+=y
        row.update(positive=p,negative=q);results[mode]=row
    print(seed,[(m,r['status'],r.get('absorbed'),r.get('auto_global'),round(r['normal_ms'],2),round(r['recovery_ms'],2),r.get('reused'))for m,r in results.items()],flush=True)
    return dict(seed=seed,n=n,initial=initial,rows=results)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('triple_results.json')
    for seed in (22681,22683,22687):out.append(run(seed));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
