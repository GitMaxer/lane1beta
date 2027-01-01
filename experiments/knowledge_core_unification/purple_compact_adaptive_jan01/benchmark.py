"""Held source-complete geometry scheduling; no refit from reader outcomes."""
from pathlib import Path
from statistics import median
from hashlib import sha256
from time import perf_counter
import json
import resource
import numpy as np
from ..hkb.compact_batch import FactorCache
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe,values
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_compact_issued_jan01.benchmark import route_panel
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_walsh_jan01.benchmark import build_gates,ops,mutate
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from .decoder import CostModel,AdaptiveDecoder
from .session import AdaptiveSession

MODE_PATH=Path(__file__).with_name('model.json')
HELD=((22041,48,'mixed'),(22043,72,'skew'),(22047,24,'dense'))

def timed(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def read_check(keys,out,truth,baseline,mode):
    pos=neg=0;worst=0.
    for k,(status,f)in zip(keys,out,strict=True):
        if k not in truth:assert f is None;neg+=1;continue
        assert status=='recovered'and _same_field(f,truth[k]),(mode,k,status)
        err=float(np.max(np.abs(values(f)-values(baseline[k]))))
        if mode=='packed_flat':
            assert tuple((i,l)for i,l,_ in f.rows)==tuple((i,l)for i,l,_ in baseline[k].rows)and err<=2e-8
        else:assert _same_field(f,baseline[k]),(mode,k,err)
        worst=max(worst,err);pos+=1
    return pos,neg,worst
def schedule(keys,memory,seed,regime,count=32):
    rng=np.random.default_rng(seed);contexts=sorted({k[1]for k in keys if k[1]!='missing'})
    hot=[k for k in keys if k[1]in contexts[:2]];opposite=[k for k in keys if k[1]in contexts[-2:]]
    # Deliberately adversarial page cycle: lowest/highest layout,
    # then next lowest/highest, irrespective of source content.
    pages=[tuple(s.key for s in p.slots)for p in memory.pages]
    order=[]
    for i in range((len(pages)+1)//2):
        order.append(i)
        if len(pages)-1-i!=i:order.append(len(pages)-1-i)
    cursor=0;batches=[]
    for t in range(count):
        size=(1,4,16)[t%3];batch=[]
        for _ in range(size):
            if regime=='uniform':group=keys
            elif regime=='hot':group=hot if rng.random()<.85 else keys
            elif regime=='opposite':group=opposite if rng.random()<.85 else keys
            elif regime=='alternating':
                group=pages[order[cursor%len(order)]]if order else keys;cursor+=1
            elif regime=='scan':
                group=(keys[cursor%len(keys)],);cursor+=1
            else:raise ValueError(regime)
            batch.append(group[int(rng.integers(len(group)))])
        batches.append(tuple(batch))
    return batches
def create_arms(model):
    return {'adaptive_2m':AdaptiveDecoder(model,2<<20),
            'adaptive_static_2m':AdaptiveDecoder(model,2<<20,adapt=False),
            'adaptive_256k':AdaptiveDecoder(model,256<<10),
            'adaptive_static_256k':AdaptiveDecoder(model,256<<10,adapt=False),
            'dense_2m':FactorCache(2<<20),'dense_256k':FactorCache(256<<10),
            'walsh_2m':WalshCache(2<<20,0,32<<20,backend='numpy'),'walsh_256k':WalshCache(256<<10,0,32<<20,backend='numpy'),
            'exact_svd':None,'packed_flat':None}
def bind(mode,cache,compact,flat):
    if mode=='packed_flat':return flat.issued.read_batch,flat.propose
    if isinstance(cache,AdaptiveDecoder):
        s=AdaptiveSession(compact.issued,cache);return s.read_batch,s.propose
    if isinstance(cache,WalshCache):
        s=WalshSession(compact.issued,cache);return s.read_batch,s.propose
    return lambda ks:compact.issued.read_batch(ks,cache),lambda routes,**kw:compact.propose(routes,cache=cache,**kw)
def audit(compact,flat,keys,model,arms,seed,workload,ids,places):
    truth={};baseline={}
    for start in range(0,len(keys),16):
        batch=keys[start:start+16];out=compact.issued.read_batch(batch)
        for k,(status,f)in zip(batch,out,strict=True):
            actual=factual(compact.owner,_probe(k)).paired
            if actual.rows:assert status=='recovered'and _same_field(f,actual);truth[k]=actual;baseline[k]=f
            else:assert f is None
    assert compact.owner.dumps()==flat.owner.dumps()and seal(compact.issued.root)==seal(flat.issued.root)
    batches=schedule(keys,compact.issued.memory,seed,workload)
    panel=route_panel(compact.owner,ids,places);references=[]
    # Predetermined diverse route probes plus one multi-route query.
    indices=sorted(set((0,2,min(3,len(panel)-1),len(panel)-1)))
    for i in indices:
        route,maxscore=panel[i];policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5)
        references.append(((route,),policy,compact.propose((route,),**policy)))
    if len(panel)>3:
        routes=(panel[0][0],panel[3][0]);policy=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5)
        references.append((routes,policy,compact.propose(routes,**policy)))
    rows={}
    for mode,c in arms.items():
        before=c.accounting()if c else {};(read,propose),bind_ms=timed(lambda:bind(mode,c,compact,flat))
        ts=[];positive=negative=0;worst=0.
        for batch in batches:
            out,ms=timed(lambda:read(batch));p,q,e=read_check(batch,out,truth,baseline,mode)
            positive+=p;negative+=q;worst=max(worst,e);ts.append((len(batch),ms))
        semantic=[]
        for routes,policy,ref in references:
            out,ms=timed(lambda:propose(routes,**policy));err,eligible=compare_proposals(out,ref)
            if mode!='packed_flat':assert out.request_sha==ref.request_sha and out.generation==ref.generation and out.source_directory==ref.source_directory and out.epoch==ref.epoch
            semantic.append(dict(status=out.status,eligible=eligible,error=err,ms=ms))
        after=c.accounting()if c else {}
        # Complete corpus audit uses separate cold geometry caches, so these
        # validation reads cannot warm or steer the timed workload/churn.
        independent=create_arms(model)[mode];(iread,_),_=timed(lambda:bind(mode,independent,compact,flat));ap=an=0
        for start in range(0,len(keys),16):
            batch=keys[start:start+16];p,q,e=read_check(batch,iread(batch),truth,baseline,mode);ap+=p;an+=q;worst=max(worst,e)
        rows[mode]=dict(scheduled_positive=positive,scheduled_negative=negative,audit_positive=ap,audit_negative=an,max_reference_error=worst,
                        bind_ms=bind_ms,workload_ms=sum(ms for _,ms in ts),proposal_ms=sum(x['ms']for x in semantic),total_ms=bind_ms+sum(ms for _,ms in ts)+sum(x['ms']for x in semantic),
                        times={str(size):dict(median_ms=median(ms for q,ms in ts if q==size),p95_ms=float(np.percentile([ms for q,ms in ts if q==size],95)))for size in (1,4,16)},
                        semantic=semantic,before=before,after=after)
        if isinstance(c,AdaptiveDecoder):assert after['total_bytes']<=after['budget']
    # Under a real strict model cap, report honest refusals and exact parity
    # for any surviving known result. No lowered source gate.
    strict=AdaptiveDecoder(model,256<<10,512<<10);ss=AdaptiveSession(compact.issued,strict);counts=dict(recovered=0,refused=0,negative=0)
    for start in range(0,len(keys),16):
        batch=keys[start:start+16]
        for k,(status,f)in zip(batch,ss.read_batch(batch),strict=True):
            if k not in truth:assert f is None;counts['negative']+=1
            elif f is None:counts['refused']+=1
            else:assert _same_field(f,truth[k])and _same_field(f,baseline[k]);counts['recovered']+=1
    return rows,counts|{'accounting':strict.accounting()}
def run(seed,n,regime,model,model_hash):
    compact,flat,states,places,receipts,fr,build=build_gates(seed,n,regime);ids=[w for w in states if w!='duplicate']
    keys=tuple(key(w,places[w])for w in states)+(key('spare',places[ids[0]]),key('spare',('lab','missing',7)))
    arms=create_arms(model);phases=[]
    phasespec=(('initial','uniform'),('hot_shift','hot'),('revise','hot'),('mask_growth','alternating'),('revoke','scan'),('single_witness','opposite'),('qualify_spare','opposite'))
    for phase,workload in phasespec:
        changed={}
        if phase not in ('initial','hot_shift'):
            changed['compact']=mutate(compact,ops(phase,states,places,receipts,ids));changed['flat']=mutate(flat,ops(phase,states,places,fr,ids))
        rows,strict=audit(compact,flat,keys,model,arms,seed+len(phases)*101,workload,ids,places)
        assert sha256(MODE_PATH.read_bytes()).hexdigest()==model_hash
        phases.append(dict(phase=phase,workload=workload,mutation=changed,rows=rows,strict=strict,compact_wire=compact.allocation(),flat_wire=flat.allocation(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,n,phase,workload,[(mode,round(r['total_ms'],1),r['after'].get('assigned'),r['scheduled_positive'])for mode,r in rows.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,model_sha256=model_hash,build=build,phases=phases)
if __name__=='__main__':
    raw=MODE_PATH.read_bytes();model=CostModel.parse(json.loads(raw));h=sha256(raw).hexdigest();out=[];target=Path(__file__).with_name('results.json')
    for seed,n,regime in HELD:
        out.append(run(seed,n,regime,model,h));target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
