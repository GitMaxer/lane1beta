"""Certified impossible controls and honest search-limit control."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,raw_cost
from ..purple_compact_sole_jan01.gate import CompactGate,initial_descriptors,combined_cost
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_structure_jan01.benchmark import check
from ..purple_compact_churn_jan01.gate import ChurnGate
from ..purple_compact_churn_jan01.planner import ChurnPolicy
from .recovery import recover,RecoveryPolicy,certified_bounds

def raw_impossible(seed):
    body,states,places,_=make(seed,6,'skew');base=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10);ds=initial_descriptors(body,Incidence(body),base)[0];ss=tuple(Slot(k,int(v[0],16),v[1])for k,v in sorted(ds.items()));cap=raw_cost(ss,256,'hybrid')+256;p=replace(base,layout_budget=cap);g=ChurnGate(body,p,1<<30);old=g.issued
    w='datum-0000';new=(('spare',('lab','new-context',8)),('datum-0001',('lab','new-context',9)))
    ops=tuple(Write(report('obs-new-'+who,c,who,states[w],place=place),None)for who,place in new for c in ('red','blue'));d=g.commit(g.prepare(old,ops));r=recover(g,d,expected_cap=g.combined_budget,expected_raw_cap=cap,stages=('local','context','global'));assert r['status']=='proved_raw_infeasible'and not r['stages']and g.pending is d and not old.current()
    fb,_,_,_=make(seed,6,'skew');fg=CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',cap,0,0),1<<30);fd=fg.commit(fg.prepare(fg.issued,ops));m=fg.build_candidate(fd);q=fg.issue(m,fd);assert q.current()and seal(q.root)==d.source_seal and fb.dumps()==body.dumps()
    keys=tuple(key(x,places[x])for x in states)+tuple(key(w,p)for w,p in new);truth={k:factual(fb,_probe(k)).paired for k in keys};pos,neg=check(keys,q.read_batch(keys),truth)
    return dict(seed=seed,kind='raw_impossible',result=r,flat=dict(status='issued',positive=pos,negative=neg,combined=fg.allocation()['combined']))

def combined_impossible(seed):
    body,states,places,_=make(seed,6,'skew');p=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10);g=ChurnGate(body,p,1<<30);old=g.issued;cap=g.allocation()['combined'];g.combined_budget=cap;rng=np.random.default_rng(seed);state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,32,replace=False)}
    ops=tuple(Write(report('obs-single-'+str(i),'red','spare',state,place=('lab',f'new-{i:02}',7)),None)for i in range(32));d=g.commit(g.prepare(old,ops));assert d.source_seal==old.source_seal and d.epoch>old.epoch;r=recover(g,d,expected_cap=cap,expected_raw_cap=p.layout_budget,stages=('local','context','global'));assert r['status']=='proved_combined_infeasible'and not r['stages']and g.pending is d and not old.current()
    fb,_,_,_=make(seed,6,'skew');fg=CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',32768,0,0),cap);fd=fg.commit(fg.prepare(fg.issued,ops));m=fg.build_candidate(fd);need=combined_cost(m,fg.incidence,fd.root)['combined'];assert need>cap
    try:fg.issue(m,fd)
    except ValueError as exc:flat=dict(status='pending',reason=str(exc),required=need,cap=cap)
    else:raise AssertionError('impossible flat admitted')
    assert fg.pending is fd and not fg.issued.current()and fd.source_seal==d.source_seal and fb.dumps()==body.dumps()
    return dict(seed=seed,kind='combined_impossible',result=r,flat=flat,source_epoch_only=True)

def exhaustion(seed):
    body,states,places,_=make(seed,12,'mixed');p=CodecPolicy(('sense',),seed,'compact','sticky',65536,256<<10,128<<10);g=ChurnGate(body,p,1<<30);old=g.issued;w='datum-0004';place=places[w]
    ops=tuple(Write(report(src,c,who,states[w],place=place),None)for src,who in (('obs-spare','spare'),('obs-alternate','datum-0006'))for c in ('red','blue'));d=g.commit(g.prepare(old,ops));caps=dict(expected_cap=g.combined_budget,expected_raw_cap=p.layout_budget)
    short=recover(g,d,**caps,policy=RecoveryPolicy(seconds=(1e-9,20.,90.)),stages=('local',));assert short['status']=='search_exhausted'and g.pending is d
    limited=recover(g,d,**caps,policy=RecoveryPolicy(checks=(1,8192,16384)),stages=('local',));assert limited['status']=='search_exhausted'and g.pending is d
    result=recover(g,d,**caps,stages=('local',));assert result['status']=='issued'and g.issued.current()and not old.current()and g.combined_budget==caps['expected_cap'];assert result['bounds']['raw_lower']<=g.issued.memory.stats['structural_cost'] and result['bounds']['combined_lower']<=g.allocation()['combined']
    return dict(seed=seed,kind='search_exhaustion',time=short,checks=limited,retry=result)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('bounds_results.json')
    for i,fn in enumerate((raw_impossible,combined_impossible,exhaustion)):
        for seed in (22781+i*10,22783+i*10,22787+i*10):
            r=fn(seed);out.append(r);path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(seed,r['kind'],r.get('result',r.get('retry'))['status'],flush=True)
