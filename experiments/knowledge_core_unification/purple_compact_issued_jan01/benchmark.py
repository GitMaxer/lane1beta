"""Fresh-world source-complete geometry churn and common semantic control."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import resource
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record,report,read_packet
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import Memory,_probe
from ..hkb.lattice import Field
from ..hkb.compact_batch import FactorCache
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import records
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .adapter import Coordinator

def make(seed,n,regime):
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(n)]
    b=KnowledgeBody('issued-'+regime,ids+['duplicate','spare','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    states={};places={};receipts={}
    for i,w in enumerate(ids):
        mask=(1,3,7,9,13,16)[i%6]if regime=='mixed'else(1,1,2,2,3,4)[i%6]
        indices=np.arange(mask)if regime=='skew'else rng.choice(64,mask,replace=False)
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) if i%2 else tuple(map(float,np.eye(3)[i%3])) for j in indices}
        place=('lab',f'context-{i//6}',7);states[w]=state;places[w]=place;receipts[w]=record(b,'obs-'+w,w,state,place=place)
    w='duplicate';states[w]=dict(states[ids[0]]);places[w]=places[ids[0]];receipts[w]=record(b,'obs-'+w,w,states[w],place=places[w])
    return b,states,places,receipts

def now():return perf_counter()
def timed(fn):
    t=now();v=fn();return v,(now()-t)*1e3
def semantics(rows,policy):
    if not rows:return 'unknown',None
    best=rows[0]['distance'];gap=rows[1]['distance']-best if len(rows)>1 else float('inf')
    e=error_bound(policy['level_weight']);margin=max(policy['min_margin'],1e-8)
    if best-e<=policy['max_score']<best+e:return 'numerical_abstain',None
    if best>policy['max_score']:return 'distance_abstain',None
    if gap<=margin:return 'ambiguous',None
    if gap<=margin+2*e:return 'numerical_abstain',None
    return 'candidate_only',rows[0]['address']

def route_panel(body,ids,places):
    targets=(ids[0],ids[len(ids)//3],ids[-1])
    out=[]
    for w in targets:
        k=key(w,places[w]);f=factual(body,_probe(k)).paired
        if not f.rows:continue
        route=Route(places[w],'sense','agent','patient',f);out.append((route,.4))
        softened=Field(tuple((i,l,tuple(.9*x+.1/3 for x in p))for i,l,p in f.rows))
        out.append((Route(places[w],'sense','agent','patient',softened),.4))
        out.append((route,0.)) # score-boundary abstention
    f=factual(body,_probe(key(ids[0],places[ids[0]]))).paired
    if f.rows:out.append((Route(('lab','absent',7),'sense','agent','patient',f),.4))
    return out

def audit(co,keys,truth,caches,seed):
    rng=np.random.default_rng(seed);out={}
    panels=route_panel(co.gate.owner,[k[5]for k in keys if k[1]!='missing' and k[5] not in ('duplicate','spare')],{k[5]:k[:3]for k in keys if k[1]!='missing'})
    references=[]
    for route,maxscore in panels:
        policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5)
        reference,ms=timed(lambda:co.interface.propose((route,),**policy))
        references.append((route,policy,reference,ms))
    for mode,view in co.views.items():
        cache=caches.get(mode);positive=negative=0;worst=0.;t=now()
        for start in range(0,len(keys),16):
            batch=keys[start:start+16];rows=view.read_batch(batch,cache)
            for k,(status,f)in zip(batch,rows,strict=True):
                if k not in truth:assert f is None;negative+=1;continue
                assert status=='recovered' and _same_field(f,truth[k]),(mode,k,status)
                positive+=1
                from ..hkb.superposition import values
                worst=max(worst,float(np.max(np.abs(values(f)-values(truth[k])))))
        audit_ms=(now()-t)*1e3;times={}
        for size in (1,4,16):
            rng2=np.random.default_rng(seed+size);rs=[]
            for _ in range(8):
                batch=tuple(keys[int(i)]for i in rng2.integers(len(keys),size=size))
                rows,ms=timed(lambda:view.read_batch(batch,cache));rs.append(ms)
                for k,(status,f)in zip(batch,rows,strict=True):
                    assert f is None if k not in truth else status=='recovered' and _same_field(f,truth[k])
            times[str(size)]=median(rs)
        semantic=[]
        for route,policy,ref,reference_ms in references:
            rows,ms=timed(lambda:view.candidate_rows(route,cache,policy['min_coverage'],policy['level_weight']))
            rr=ref.routes[0];expected=rr['hits']
            assert {r['address']for r in rows}=={r['address']for r in expected}
            assert len(rows)==rr['eligible']
            d=0.
            for r in rows:
                e=next(x for x in expected if x['address']==r['address'])
                assert r['pins']==e['pins'] and r['proof']==e['proof'] and r['coverage']==e['coverage'] and r['support']==e['support']
                d=max(d,abs(r['distance']-e['distance']))
            assert d<=1e-8
            status,selected=semantics(rows,policy);assert status==rr['status'] and selected==rr['candidate'],(mode,status,rr['status'],selected,rr['candidate'])
            semantic.append(dict(status=status,eligible=len(rows),max_distance_error=d,compact_ms=ms,common_ms=reference_ms))
        out[mode]=dict(positive=positive,negative=negative,max_field_error=worst,audit_ms=audit_ms,read_median_ms=times,semantic=semantic,allocation=view.allocation(),cache=cache.accounting()if cache else {},stats=dict(view._draft.stats))
    return out

def run(seed,n,regime):
    b,states,places,receipts=make(seed,n,regime);ids=[w for w in states if w!='duplicate']
    keys=tuple(key(w,places[w])for w in states)+(key('spare',('lab','missing',7)),)
    m,stock_ms=timed(lambda:Memory.acquire(b,('sense',),width=256,seed=seed));interface,gate_ms=timed(lambda:BodyInterface(m,b))
    co,build_ms=timed(lambda:Coordinator(interface,seed,n*4096+65536,2**30,('sticky','full','full_context','flat')))
    fixed_cap=max(v.allocation()['combined']for v in co.views.values())*5//4+4096;co.total_budget=fixed_cap
    initial=dict(stock_ms=stock_ms,gate_ms=gate_ms,coordinator_build_ms=build_ms,metrics=co.last_metrics,cap=fixed_cap,
                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    caches={k:FactorCache(8<<20)for k in ('sticky','full','full_context')}
    phases=[]
    for phase in ('initial','revise','revoke','mask_growth','single_witness'):
        before={k:v for k,v in co.views.items()};old_epoch=co.gate.issued.epoch;old_generation=co.gate.issued.generation
        if phase=='revise':
            w=ids[n//2];state={j:(p[1],p[2],p[0])for j,p in states[w].items()};ops=tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in ('red','blue'))
        elif phase=='revoke':ops=tuple(Revoke(r)for r in receipts[ids[n//3]])
        elif phase=='mask_growth':
            w=ids[-1];state=dict(states[w]);i=next(i for i in range(64)if i not in state);state[i]=(.2,.3,.5);ops=tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in ('red','blue'))
        elif phase=='single_witness':ops=(Write(report('obs-spare','red','spare',states[ids[0]],place=places[ids[0]]),None),)
        if phase!='initial':
            co.write(ops);assert all(not v.current()for v in before.values())
            pending=co.gate.pending
            _,resume_ms=timed(co.resume)
            assert all(not v.current()for v in before.values())
        else:resume_ms=0.
        assert all(v.current()and v.allocation()['combined']<=fixed_cap for v in co.views.values())
        truth={k:factual(b,_probe(k)).paired for k in keys if factual(b,_probe(k)).paired.rows}
        rows=audit(co,keys,truth,caches,seed+len(phases)*101)
        # Exact descriptor completeness against authoritative Gate root, not
        # merely the subset of scheduled address reads.
        for mode,v in co.views.items():
            assert v._draft.stats['slots']==co.gate.issued.count==len(records(co.gate.issued.root))
        phases.append(dict(phase=phase,epoch=co.gate.issued.epoch,authority_generation=co.gate.issued.generation,old_epoch=old_epoch,old_generation=old_generation,resume_ms=resume_ms,metrics=co.last_metrics,rows=rows,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,n,phase,[(mode,round(r['audit_ms'],2),r['allocation']['combined'],r['positive'],len(r['semantic']))for mode,r in rows.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,initial=initial,phases=phases)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('results.json')
    for seed,n,regime in ((21721,24,'skew'),(21731,48,'mixed'),(21739,72,'skew')):
        out.append(run(seed,n,regime));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
