"""Fresh-world, matched query schedule benchmark for generation-pinned reads."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json
import resource
import tracemalloc
import numpy as np
from .body import KnowledgeBody
from .bound_world import report
from .hybrid_benchmark import key
from .joint import factual
from .superposition import Memory,Slot,_probe,values,TOL
from .compact_hybrid import CompactPage
from .compact_batch import SourceTracker,CompactGeneration,FactorCache,_chart_keys,_all_keys

SEEDS=(21301,21307,21319)
def make(seed,n,regime):
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(n)]
    b=KnowledgeBody('batch-'+regime,ids+['sensor'],{'sense':('agent','patient')},deep_limit=4096)
    states={};places={};receipts={}
    for i,w in enumerate(ids):
        mask=(1,2,4,8,12,16)[i%6] if regime=='mixed' else (1,1,2,2,3,4)[i%6]
        indices=np.arange(mask) if regime=='skew' else rng.choice(64,mask,replace=False)
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) if i%2 else tuple(map(float,np.eye(3)[i%3])) for j in indices}
        place=('lab',f'context-{i//6}',7);states[w]=state;places[w]=place
        receipts[w]=[b.write(report('obs-'+w,g,w,state,place=place)).receipt for g in ('red','blue')]
    return b,states,places,receipts

def source_truth(b,keys):
    truth={}
    for k in keys:
        f=factual(b,_probe(k))
        if f.paired.rows:truth[k]=f.paired
    return truth

class StockReader:
    def __init__(self,memory,grouped):
        self.memory=memory;self.grouped=grouped
        self.idx={s.key:(i,s) for i,p in enumerate(memory.pages)for s in p.slots}
    def read_batch(self,keys):
        m=self.memory
        if not m.current():return tuple(('stale',None)for _ in keys)
        if not m.content_current():return tuple(('interference',None)for _ in keys)
        out=[];decoded={}
        for k in keys:
            if k not in self.idx:out.append(('missing',None));continue
            i,s=self.idx[k];p=m.pages[i]
            if self.grouped:
                if i not in decoded:decoded[i]=p.unbind(m.seed)
                found=decoded[i]
            else:found=p.unbind(m.seed)
            if found is None:out.append(('interference',None));continue
            f=factual(m.owner,_probe(k));good=f.paired.rows and Slot.from_facts(k,f)==s and np.max(np.abs(values(found[k])-values(f.paired)))<=TOL
            out.append(('recovered',found[k])if good else ('source_mismatch',None))
        return tuple(out) if m.current() else tuple(('stale',None)for _ in keys)
    def allocation(self):
        a=self.memory.allocation();from .contract import encode
        return sum(a[k]for k in ('payload','directory','generation_and_epoch'))+len(encode([(k,i)for k,(i,s)in self.idx.items()]))

class FlatAddress:
    """Strong independent one-record packed direct control. Same source gate."""
    def __init__(self,body,keys,seed,previous=None):
        self.body=body;self.epoch=body._atlas.epoch;self.pages={};self.reused=0
        for k in keys:
            f=factual(body,_probe(k))
            if not f.paired.rows:continue
            s=Slot.from_facts(k,f);old=previous.pages.get(k)if previous else None
            if old and old.slots==(s,):self.pages[k]=old;self.reused+=1;continue
            p=CompactPage.capture(body,(s,),256,seed,'flat');assert p is not None;self.pages[k]=p
    def read_batch(self,keys):
        if self.body._atlas.epoch!=self.epoch:return tuple(('stale',None)for _ in keys)
        out=[];done={}
        for k in keys:
            if k not in done:
                p=self.pages.get(k)
                if p is None:done[k]=('missing',None)
                else:
                    status,f=p.recover();done[k]=status,(f[k]if f else None)
            out.append(done[k])
        return tuple(out)if self.body._atlas.epoch==self.epoch else tuple(('stale',None)for _ in keys)
    def allocation(self):
        from .contract import encode
        return sum(p.allocation()['total']for p in self.pages.values())+len(encode(tuple(self.pages)))+72

class FlatTracked(FlatAddress):
    # Strong direct packed memory with authentic identical delta journal,
    # one shared directory header rather than duplicating address envelopes.
    def __init__(self,tracker,seed,previous=None):
        from .contract import require
        require(tracker.intact(),'untracked source')
        self.tracker=tracker;self.body=tracker.body;self.tip=tracker.tip;self.epoch=self.tip[0];self.seed=seed
        if previous is None:
            keys=set(_all_keys(self.body,('sense',)));self.pages={}
        else:
            charts=tracker.affected(previous.tip);keys=set()
            for c in charts:keys.update(_chart_keys(self.body,c))
            self.pages={k:p for k,p in previous.pages.items() if k[:4] not in charts}
        self.reused=len(self.pages);self.scanned=len(keys);self.source_checks=self.scanned
        for k in sorted(keys):
            f=factual(self.body,_probe(k))
            if not f.paired.rows:continue
            s=Slot.from_facts(k,f);old=previous.pages.get(k)if previous else None
            if old and old.slots==(s,):self.pages[k]=old;self.reused+=1;continue
            p=CompactPage.capture(self.body,(s,),256,seed,'flat');assert p is not None;self.pages[k]=p;self.source_checks+=1
        require(tracker.intact() and tracker.tip==self.tip,'concurrent mutation')
    def refresh(self):
        return FlatTracked(self.tracker,self.seed,self)
    def read_batch(self,keys):
        if not self.tracker.intact() or self.tip!=self.tracker.tip:return tuple(('stale',None)for _ in keys)
        return super().read_batch(keys)
    def allocation(self):
        from .contract import encode
        from hashlib import sha256
        directory=encode(['hkb.flat-tracked.v1',self.body._owner.namespace,self.seed,self.tip,[(k,hex(p.slots[0].mask),p.slots[0].proof,p.mode,sha256(p.payload).hexdigest(),p.seal)for k,p in sorted(self.pages.items())]])
        return len(directory)+64+sum(len(p.payload)for p in self.pages.values())

def check(keys,output,truth):
    pos=neg=0
    for k,(status,f)in zip(keys,output,strict=True):
        if k not in truth:assert f is None;neg+=1
        else:
            assert status=='recovered' and f is not None and f.mask==truth[k].mask,(k,status)
            assert np.max(np.abs(values(f)-values(truth[k])))<=TOL;pos+=1
    return pos,neg

def measure(read,keys,truth,seed):
    rng=np.random.default_rng(seed);out=[]
    for size in (1,4,16):
        for kind in ('random','local'):
            times=[];pos=neg=0
            for i in range(6):
                if kind=='local':
                    begin=int(rng.integers(len(keys)));batch=tuple(keys[(begin+j)%len(keys)]for j in range(size))
                else:batch=tuple(keys[int(j)]for j in rng.integers(len(keys),size=size))
                t=perf_counter();r=read(batch);times.append((perf_counter()-t)*1e3);p,n=check(batch,r,truth);pos+=p;neg+=n
            out.append(dict(size=size,kind=kind,positive=pos,negative=neg,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95))))
    return out

def timed(fn,trace=False):
    if trace:tracemalloc.start()
    t=perf_counter();obj=fn();ms=(perf_counter()-t)*1e3
    if trace:_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    else:peak=None
    return obj,dict(ms=ms,trace_peak=peak,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def run(seed,n,regime):
    body,states,places,receipts=make(seed,n,regime);tracker=SourceTracker(body);ids=list(states)
    keys=sorted(key(w,places[w])for w in ids);keys+= [key(ids[0],('lab','absent',7))]
    # Budget derived solely from initial source size upper bound, not test queries.
    # Structural raw budget and actual compressed budget both enforced.
    raw_budget=65536+n*4096;budget=raw_budget*2
    models={};results={};caches={name:FactorCache(v)for name,v in [('cache1m',1<<20),('cache8m',8<<20)]}
    for policy in ('compact','flat','raw'):
        m,build=timed(lambda:CompactGeneration.acquire(tracker,('sense',),seed,raw_budget,budget,policy))
        print('build',seed,policy,round(build['ms'],1),flush=True);models[policy]=m;results[policy]={'build':build,'allocation':m.allocation(),'plan':dict(m._stats),'planner_cache':m._layout_cache.accounting()}
    m,build=timed(lambda:Memory.acquire(body,('sense',),width=256,seed=seed));models['stock']=StockReader(m,True);results['stock']={'build':build,'allocation':models['stock'].allocation()}
    m,build=timed(lambda:FlatAddress(body,keys,seed));models['flat_address']=m;results['flat_address']={'build':build,'allocation':m.allocation()}
    m,build=timed(lambda:FlatTracked(tracker,seed));models['flat_delta']=m;results['flat_delta']={'build':build,'allocation':m.allocation(),'scanned':m.scanned,'source_checks':m.source_checks}
    phases=[]
    for phase in ('initial','revise','revoke'):
        if phase!='initial':
            if phase=='revise':
                w=ids[n//2];state={j:(p[1],p[2],p[0])for j,p in states[w].items()}
                for g in ('red','blue'):tracker.write(report('obs-'+w,g,w,state,revision=1,place=places[w]),expected_prior=0)
            else:
                for r in receipts[ids[n//3]]:tracker.revoke(r)
            refresh={}
            for pol,old in list(models.items()):
                if pol=='stock':fn=lambda:StockReader(old.memory.refresh(),True)
                elif pol=='flat_address':fn=lambda:FlatAddress(body,keys,seed,old)
                else:fn=old.refresh
                new,t=timed(fn);models[pol]=new;assert all(r[0]=='stale' for r in (old.read_batch((keys[0],))))
                refresh[pol]=dict(t,allocation=new.allocation(),plan=dict(new._stats)if hasattr(new,'_stats')else None,planner_cache=new._layout_cache.accounting()if hasattr(new,'_layout_cache')else None,reused=getattr(new,'reused',None),scanned=getattr(new,'scanned',None),source_checks=getattr(new,'source_checks',None))
            tracker.prune(tracker.tip)
        else:refresh={}
        truth=source_truth(body,keys);compact=models['compact'];stock=models['stock']
        readers={'compact_scalar':lambda k:compact.read_batch(k,grouped=False),'compact_grouped':compact.read_batch,'compact_cached_1m':lambda k:compact.read_batch(k,caches['cache1m']),'compact_cached_8m':lambda k:compact.read_batch(k,caches['cache8m']),'packed_flat_grouped':models['flat'].read_batch,'raw_grouped':models['raw'].read_batch,'stock_scalar':StockReader(stock.memory,False).read_batch,'stock_grouped':stock.read_batch,'packed_flat_address':models['flat_address'].read_batch,'packed_flat_delta':models['flat_delta'].read_batch}
        rows={}
        for name,fn in readers.items():
            rows[name]=measure(fn,keys,truth,seed+len(phases)*101)
            print('read',seed,phase,name,flush=True)
        # Full exact source audit includes all available addresses after each mutation.
        audits={}
        for name,fn in readers.items():
            count=[0,0]
            for i in range(0,len(keys),16):
                sub=tuple(keys[i:i+16]);p,q=check(sub,fn(sub),truth);count[0]+=p;count[1]+=q
            audits[name]=count
        phases.append(dict(phase=phase,refresh=refresh,rows=rows,audits=audits,factors={k:c.accounting()for k,c in caches.items()}))
    # Additional tracked peak on hot read, full RSS high-water above captures cumulative process not per-model attribution.
    scratch={}
    for name,fn in readers.items():
        _,scratch[name]=timed(lambda:fn(tuple(keys[:16])),trace=True)
    return dict(seed=seed,n=n,regime=regime,results=results,phases=phases,scratch=scratch,journal_bytes=len(body.dumps()),tracking_entries=len(tracker.changes))

def main():
    out=[];target=Path(__file__).with_name('compact_batch_results.json')
    for seed,n,regime in zip(SEEDS,(48,72,108),('skew','mixed','skew')):
        r=run(seed,n,regime);out.append(r);target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print(seed,n,regime,'initial alloc',[(k,v['allocation'])for k,v in r['results'].items()],flush=True)
        for p in r['phases']:print(p['phase'],p['audits'],flush=True)
if __name__=='__main__':main()
