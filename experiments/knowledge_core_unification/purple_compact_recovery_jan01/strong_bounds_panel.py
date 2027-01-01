"""Controls where stronger necessary width or mandatory metadata is decisive."""
from pathlib import Path
import json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record,report
from ..hkb.contract import encode
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Incidence
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate,initial_descriptors,combined_cost
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_structure_jan01.benchmark import check
from ..purple_compact_churn_jan01.gate import ChurnGate
from .recovery import recover,certified_bounds

def threshold_world(seed):
    rng=np.random.default_rng(seed);old=['old-a','old-b','old-c'];new=['new-a','new-b'];b=KnowledgeBody('threshold-proof',old+new+['sensor'],{'sense':('agent','patient')},deep_limit=4096);states={};place=('lab','one',7)
    for w in old+new:
        s={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,33,replace=False)};states[w]=s
        if w in old:record(b,'obs-'+w,w,s,place=place)
    return b,states,place,old,new

def threshold_case(seed):
    b,states,place,old,new=threshold_world(seed);p0=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10);ds=initial_descriptors(b,Incidence(b),p0)[0];ss=[Slot(k,int(v[0],16),v[1])for k,v in ds.items()]
    # Preflight projected metadata lengths only; fake proof is NOT supplied
    # to the authoritative gate, only its fixed 64-character serialization.
    projected=ss+[Slot(key(w,place),sum(1<<j for j in states[w]),'0'*64)for w in new]
    basic=2048*((sum(s.mask.bit_count()for s in projected)+63)//64)+sum(len(encode(s.key))+len(encode(hex(s.mask)))+len(encode(s.proof))for s in projected);cap=basic+128
    p=CodecPolicy(('sense',),seed,'compact','sticky',cap,256<<10,128<<10);g=ChurnGate(b,p,1<<30);old_m=g.issued;ops=tuple(Write(report('obs-'+w,c,w,states[w],place=place),None)for w in new for c in ('red','blue'));d=g.commit(g.prepare(old_m,ops));bound=certified_bounds(g,d);assert bound['raw_basic_lower']<=cap<bound['raw_lower'];r=recover(g,d,expected_cap=g.combined_budget,expected_raw_cap=cap,stages=('local','context','global'));assert r['status']=='proved_raw_infeasible'and not r['stages']and g.pending is d
    fb,_,_,_,_=threshold_world(seed);fg=CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',cap,0,0),1<<30);fd=fg.commit(fg.prepare(fg.issued,ops));q=fg.issue(fg.build_candidate(fd),fd);assert q.current()and seal(q.root)==d.source_seal and fb.dumps()==b.dumps();keys=tuple(key(w,place)for w in old+new);truth={k:factual(fb,_probe(k)).paired for k in keys};pos,neg=check(keys,q.read_batch(keys),truth)
    return dict(seed=seed,kind='threshold_raw_impossible',basic_lower=bound['raw_basic_lower'],strong_lower=bound['raw_lower'],raw_cap=cap,result=r,flat=dict(status='issued',positive=pos,negative=neg))

def metadata_case(seed):
    rng=np.random.default_rng(seed);state={int(j):tuple(map(float,rng.dirichlet(np.ones(3))))for j in rng.choice(64,32,replace=False)};ops=tuple(Write(report('obs-single-'+str(i),'red','spare',state,place=('lab',f'new-{i:02}',7)),None)for i in range(8));p=CodecPolicy(('sense',),seed,'compact','sticky',32768,256<<10,128<<10)
    # Independent deterministic source storage preflight, before actual fixed cap.
    b,_,_,_=make(seed,6,'skew');g=ChurnGate(b,p,1<<30);initial=g.allocation()['combined'];d=g.commit(g.prepare(g.issued,ops));bound=certified_bounds(g,d);cap=bound['source_exact']+(bound['combined_lower']-bound['source_exact'])//2;assert cap>=initial and bound['source_exact']<cap<bound['combined_lower']
    b,_,_,_=make(seed,6,'skew');g=ChurnGate(b,p,cap);old=g.issued;d=g.commit(g.prepare(old,ops));assert d.source_seal==old.source_seal and d.epoch>old.epoch;r=recover(g,d,expected_cap=cap,expected_raw_cap=p.layout_budget,stages=('local','context','global'));assert r['status']=='proved_combined_infeasible'and not r['stages']and g.pending is d
    fb,_,_,_=make(seed,6,'skew');fg=CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',32768,0,0),cap);fd=fg.commit(fg.prepare(fg.issued,ops));m=fg.build_candidate(fd);need=combined_cost(m,fg.incidence,fd.root)['combined']
    try:q=fg.issue(m,fd);flat=dict(status='issued',required=need,cap=cap)
    except ValueError as exc:flat=dict(status='pending',reason=str(exc),required=need,cap=cap)
    assert fd.source_seal==d.source_seal and fb.dumps()==b.dumps()
    return dict(seed=seed,kind='metadata_combined_impossible',source_exact=bound['source_exact'],combined_lower=bound['combined_lower'],combined_cap=cap,result=r,flat=flat)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('strong_bounds_results.json')
    for seeds,fn in (((22841,22843,22847),threshold_case),((22851,22853,22857),metadata_case)):
        for seed in seeds:
            r=fn(seed);out.append(r);path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(seed,r['kind'],r['result']['status'],flush=True)
