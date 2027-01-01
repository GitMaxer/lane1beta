"""Fresh sole-M context worlds: exact field/proposal parity at equal cache cap."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import resource
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record,report
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe,values
from ..hkb.compact_batch import FactorCache
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_compact_issued_jan01.benchmark import make as make_mixed,route_panel
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from .walsh import WalshCache,walsh_decode
from .session import WalshSession

def make(seed,n,regime):
    if regime!='dense':return make_mixed(seed,n,regime)
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(n)]
    b=KnowledgeBody('issued-dense',ids+['duplicate','spare','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    states={};places={};receipts={}
    for i,w in enumerate(ids):
        mask=(8,16,24,40,56,64)[i%6];indices=rng.choice(64,mask,replace=False)
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) if i%2 else tuple(map(float,np.eye(3)[i%3])) for j in indices}
        place=('lab',f'context-{i//6}',7);states[w]=state;places[w]=place;receipts[w]=record(b,'obs-'+w,w,state,place=place)
    w='duplicate';states[w]=dict(states[ids[0]]);places[w]=places[ids[0]];receipts[w]=record(b,'obs-'+w,w,states[w],place=places[w])
    return b,states,places,receipts

def timed(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def build_gates(seed,n,regime):
    b,states,places,receipts=make(seed,n,regime);fb,fs,fp,fr=make(seed,n,regime)
    cb=n*4096+65536
    compact,cm=timed(lambda:CompactGate(b,CodecPolicy(('sense',),seed,'compact','context',cb,1<<20,128<<10),2**30))
    flat,fm=timed(lambda:CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',cb,0,0),2**30))
    cap=max(compact.allocation()['combined'],flat.allocation()['combined'])*5//4+4096
    compact.combined_budget=flat.combined_budget=cap
    return compact,flat,states,places,receipts,fr,dict(compact_build_ms=cm,flat_build_ms=fm,cap=cap)
def caches():
    return dict(dense_dual_2m=FactorCache(2<<20),dense_dual_256k=FactorCache(256<<10),
                walsh_affine_2m=WalshCache(1792<<10,256<<10,32<<20,affine=True,backend='scipy'),
                walsh_numpy_2m=WalshCache(1792<<10,256<<10,32<<20,affine=True,backend='numpy'),
                walsh_full_2m=WalshCache(1792<<10,256<<10,32<<20,affine=False,backend='scipy'),
                walsh_affine_nopair=WalshCache(2<<20,0,32<<20,affine=True,backend='scipy'),
                walsh_affine_256k=WalshCache(192<<10,64<<10,32<<20,affine=True,backend='scipy'),
                walsh_numpy_256k=WalshCache(192<<10,64<<10,32<<20,affine=True,backend='numpy'))
def ops(phase,states,places,receipts,ids):
    if phase=='revise':
        w=ids[len(ids)//2];state={j:(p[1],p[2],p[0])for j,p in states[w].items()}
        return tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in('red','blue'))
    if phase=='mask_growth':
        w=ids[1];state=dict(states[w]);i=next(i for i in range(64)if i not in state);state[i]=(.2,.3,.5)
        return tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in('red','blue'))
    if phase=='revoke':return tuple(Revoke(r)for r in receipts[ids[len(ids)//3]])
    if phase=='single_witness':return (Write(report('obs-spare','red','spare',states[ids[0]],place=places[ids[0]]),None),)
    if phase=='qualify_spare':return (Write(report('obs-spare','blue','spare',states[ids[0]],place=places[ids[0]]),None),)
    raise ValueError(phase)
def mutate(g,operations):
    old=g.issued
    delta,t1=timed(lambda:g.commit(g.prepare(old,operations)));assert not old.current()
    m,t2=timed(lambda:g.build_candidate(delta));new,t3=timed(lambda:g.issue(m,delta))
    return dict(commit_ms=t1,materialize_ms=t2,issue_ms=t3,changed_pages=new.metrics['changed_pages'],reused_pages=new.metrics['reused_pages'],verified=new.metrics['verification_fact_reads'],generation=new.generation)
def read_check(keys,out,truth,baseline,mode):
    pos=neg=0;worst=0.
    for k,(status,f)in zip(keys,out,strict=True):
        if k not in truth:assert f is None;neg+=1;continue
        assert status=='recovered'and _same_field(f,truth[k]),(k,status)
        error=float(np.max(np.abs(values(f)-values(baseline[k]))))
        # Flat is a distinct source-preserving codec: two independently
        # qualified 1e-8 fields can differ by up to 2e-8. Same-M Walsh
        # alternatives must pass the stricter single-reference 1e-8 gate.
        if mode=='packed_flat':
            assert tuple((i,l)for i,l,_ in f.rows)==tuple((i,l)for i,l,_ in baseline[k].rows) and error<=2e-8,(k,'cross-codec parity',error)
        else:assert _same_field(f,baseline[k]),(mode,k,'same-M reference parity',error)
        worst=max(worst,error);pos+=1
    return pos,neg,worst
def audit(compact,flat,keys,cache,seed,ids,places):
    m=compact.issued.memory;truth={};baseline={}
    for start in range(0,len(keys),16):
        batch=keys[start:start+16];out=compact.issued.read_batch(batch)
        for k,(status,f)in zip(batch,out,strict=True):
            actual=factual(compact.owner,_probe(k)).paired
            if actual.rows:assert status=='recovered'and _same_field(f,actual);truth[k]=actual;baseline[k]=f
            else:assert f is None
    assert compact.owner.dumps()==flat.owner.dumps()and seal(compact.issued.root)==seal(flat.issued.root)and compact.issued.epoch==flat.issued.epoch
    readers={'exact_svd':(compact.issued.read_batch,compact.propose,None),'packed_flat':(flat.issued.read_batch,flat.propose,None)}
    for name,c in cache.items():
        if isinstance(c,WalshCache):
            s=WalshSession(compact.issued,c);readers[name]=(s.read_batch,s.propose,c)
        else:readers[name]=(lambda keys,c=c:compact.issued.read_batch(keys,c),lambda routes,c=c,**p:compact.propose(routes,cache=c,**p),c)
    # Strict source-free per-page reference parity audit independent of timed caches.
    parity=WalshCache(1792<<10,256<<10,32<<20,backend='numpy')
    for p in m.pages:
        out=walsh_decode(p,parity,audit_reference=True)
        assert out is not None
        for s in p.slots:assert _same_field(out[s.key],factual(compact.owner,_probe(s.key)).paired)
    reference=[]
    panel=route_panel(compact.owner,ids,places)
    for route,maxscore in panel:
        policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5)
        ref=compact.propose((route,),**policy);reference.append(((route,),policy,ref))
    if len(panel)>3:
        routes=(panel[0][0],panel[3][0]);policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5)
        reference.append((routes,policy,compact.propose(routes,**policy)))
    rows={}
    for name,(read,propose,c)in readers.items():
        first=c.accounting()if c else {};positive=negative=0;worst=0.;t=perf_counter()
        for start in range(0,len(keys),16):
            batch=keys[start:start+16];p,q,e=read_check(batch,read(batch),truth,baseline,name);positive+=p;negative+=q;worst=max(worst,e)
        audit_ms=(perf_counter()-t)*1e3;times={};scheduled=0
        for size in (1,4,16):
            for kind in ('random','local'):
                rng=np.random.default_rng(seed+size);rs=[]
                for _ in range(6):
                    if kind=='local':
                        i=int(rng.integers(len(keys)));batch=tuple(keys[(i+j)%len(keys)]for j in range(size))
                    else:batch=tuple(keys[int(i)]for i in rng.integers(len(keys),size=size))
                    out,ms=timed(lambda:read(batch));rs.append(ms);p,q,e=read_check(batch,out,truth,baseline,name);scheduled+=p+q;worst=max(worst,e)
                times[f'{size}:{kind}']=dict(median_ms=median(rs),p95_ms=float(np.percentile(rs,95)))
        semantic=[]
        for routes,policy,ref in reference:
            v,ms=timed(lambda:propose(routes,**policy));err,eligible=compare_proposals(v,ref)
            if name!='packed_flat':assert v.request_sha==ref.request_sha and v.generation==ref.generation and v.source_directory==ref.source_directory and v.epoch==ref.epoch
            semantic.append(dict(status=v.status,eligible=eligible,error=err,proposal_ms=ms))
        rows[name]=dict(positive=positive,negative=negative,scheduled=scheduled,max_field_parity_error=worst,audit_ms=audit_ms,times=times,semantic=semantic,cache_before=first,cache_after=c.accounting()if c else {})
    # Actual hard work refusal panel: no fallback above 512KiB, exact source
    # qualification remains. Record coverage and never admit a wrong field.
    strict=WalshSession(compact.issued,WalshCache(192<<10,64<<10,512<<10,backend='scipy',fallback=False));strict_counts=dict(recovered=0,refused=0,negative=0)
    for start in range(0,len(keys),16):
        batch=keys[start:start+16]
        for k,(status,f)in zip(batch,strict.read_batch(batch),strict=True):
            if k not in truth:assert f is None;strict_counts['negative']+=1
            elif f is None:strict_counts['refused']+=1
            else:assert _same_field(f,truth[k])and _same_field(f,baseline[k]);strict_counts['recovered']+=1
    return rows,dict(parity=parity.accounting(),strict_work=strict_counts|{'cache':strict.cache.accounting()})

def run(seed,n,regime):
    compact,flat,states,places,receipts,fr,info=build_gates(seed,n,regime);ids=[w for w in states if w!='duplicate']
    keys=tuple(key(w,places[w])for w in states)+(key('spare',places[ids[0]]),key('spare',('lab','absent',7)))
    c=caches();phases=[]
    for phase in ('initial','revise','mask_growth','revoke','single_witness','qualify_spare'):
        changed={}
        if phase!='initial':
            changed['compact']=mutate(compact,ops(phase,states,places,receipts,ids));changed['flat']=mutate(flat,ops(phase,states,places,fr,ids))
        rows,controls=audit(compact,flat,keys,c,seed+len(phases)*101,ids,places)
        phases.append(dict(phase=phase,mutation=changed,rows=rows,controls=controls,compact_wire=compact.allocation(),flat_wire=flat.allocation(),layouts=[dict(width=p.width,geo=p.geo,n=sum(s.mask.bit_count()for s in p.slots),slots=len(p.slots))for p in compact.issued.pages],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,n,regime,phase,[(k,round(v['audit_ms'],2),v['positive'])for k,v in rows.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,build=info,phases=phases)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('results.json')
    for seed,n,regime in ((21921,48,'mixed'),(21931,72,'skew'),(21939,24,'dense')):
        out.append(run(seed,n,regime));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
