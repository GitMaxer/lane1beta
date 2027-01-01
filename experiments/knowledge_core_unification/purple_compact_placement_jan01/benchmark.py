"""Independent actual owner read/revise/revoke + source-neutral migration panel."""
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import json,sys,resource
from hashlib import sha256
from ..hkb.contract import encode
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from ..purple_compact_scale_jan01.gate import ScaleGate
from ..purple_compact_scale_jan01.session import ScaleSession
from ..purple_compact_scale_jan01.benchmark import operations
from ..purple_compact_structure_jan01.benchmark import check,structural_cap
from ..purple_compact_issued_jan01.benchmark import route_panel
from .gate import PlacementGate,PlacementSession
from .controller import Controller,PlacementPolicy
MODES=('context','scale','placement_static','placement','flat')
DEV=((23005,72,'mixed'),)
HELD=((23011,128,'mixed'),(23013,96,'dense'),(23017,128,'skew'))
POLICY=PlacementPolicy()

def ms(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
class Arm:
    def __init__(self,mode,seed,n,regime):
        self.mode=mode;self.body,self.states,self.places,self.receipts=make(seed,n,regime);self.seed=seed;p=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else'context'if mode=='context'else'sticky',structural_cap(n,regime),256<<10,128<<10)
        cls=PlacementGate if mode in ('placement','placement_static')else ScaleGate if mode=='scale'else CompactGate;self.gate,self.build_ms=ms(lambda:cls(self.body,p,1<<30,context_start=True)if mode in ('placement','placement_static')else cls(self.body,p,1<<30));self.controller=Controller(POLICY)if mode=='placement'else None;self.cache=None if mode=='flat'else WalshCache((1536 if mode=='placement'else 1664)<<10,0,32<<20,backend='numpy')
    def session(self):
        if self.mode=='flat':return None
        cls=PlacementSession if self.mode in ('placement','placement_static')else ScaleSession if self.mode=='scale'else WalshSession;return cls(self.gate.issued,self.cache)
    def read(self,ks):return self.gate.issued.read_batch(ks)if self.mode=='flat'else self.session().read_batch(ks)
    def propose(self,rs,**kw):return self.gate.propose(rs,**kw)if self.mode=='flat'else self.session().propose(rs,**kw)
    def update(self,ops):
        g=self.gate;old=g.issued;t=perf_counter();d=g.commit(g.prepare(old,ops));assert not old.current();c=g.build_candidate(d);new=g.issue(c,d);assert new.current();elapsed=(perf_counter()-t)*1e3
        revise_ms=0.
        if self.controller:_,revise_ms=ms(lambda:self.controller.revise(d.affected))
        return dict(ms=elapsed,history_ms=revise_ms,source_checks=c.stats['source_checks'],reused=c.stats['reused'],global_fallback=c.stats.get('global_fallback',False),generation=new.generation,epoch=new.epoch)
    def maintain(self):
        if self.controller is None:return None
        plan,info=self.controller.propose(self.gate);out=dict(plan=info,migration=None)
        if plan is not None:
            old=self.gate.issued;root=old.source_seal;epoch=old.epoch;source=self.body.dumps();t=perf_counter()
            try:r=self.gate.migrate(plan)
            except ValueError as exc:r=dict(status='refused',reason=str(exc))
            r['ms']=(perf_counter()-t)*1e3
            if r['status']=='migrated':
                _,r['history_commit_ms']=ms(lambda:self.controller.committed(plan));assert self.gate.issued.current()and not old.current()and self.gate.issued.epoch==epoch and self.gate.issued.source_seal==root and self.body.dumps()==source
                r['old_untouched']=len(old.pages)-len(plan.indices);r['actual_untouched']=sum(id(p)in{id(q)for q in self.gate.issued.pages}for i,p in enumerate(old.pages)if i not in plan.indices);assert r['old_untouched']==r['actual_untouched']
            else:assert self.gate.issued is old and old.current()and self.body.dumps()==source
            out['migration']=r
        return out
    def allocation(self):return self.gate.allocation()|dict(pages=len(self.gate.issued.pages),cache=self.cache.accounting()if self.cache else{},planner=self.gate.geometry.accounting()if hasattr(self.gate,'geometry')else{},history=self.controller.accounting()if self.controller else{})

def schedule(states,places,seed,segments=4,per=96):
    rng=np.random.default_rng(seed+627);contexts=[]
    for c in sorted({p[1]for p in places.values()}):contexts.append(tuple(key(w,places[w])for w in sorted(states)if places[w][1]==c))
    allkeys=tuple(key(w,places[w])for w in states);out=[]
    # Latent co-read groups span two role/context pages, fixed independent of
    # source values. Phase shift pairs different context neighborhoods.
    pairs1=[(0,1),(2,3),(4,5)] if len(contexts)>5 else [(0,1)]
    pairs2=[(0,len(contexts)-1),(1,len(contexts)-2),(2,len(contexts)-3)]if len(contexts)>5 else [(0,len(contexts)-1)]
    for segment in range(segments):
        for i in range(per):
            size=(4,4,16,8)[i%4]
            if segment==0:
                group=contexts[int(rng.choice(min(4,len(contexts))))]if rng.random()<.9 else allkeys
            elif segment in (1,2):
                pairs=pairs1 if segment==1 else pairs2;a,b=pairs[0]if rng.random()<.85 else pairs[int(rng.integers(len(pairs)))];half=(0 if rng.random()<.8 else 1)if segment==1 else (1 if rng.random()<.8 else 0);ca,cb=contexts[a],contexts[b];group=(ca[:max(1,len(ca)//2)]+cb[:max(1,len(cb)//2)])if half==0 else(ca[max(1,len(ca)//2):]+cb[max(1,len(cb)//2):]);group=group or allkeys
                if rng.random()<.1:group=allkeys
            else:
                # adversarial alternate unrelated pairs and scans; prevents
                # static history from always helping after a topic shift.
                if i%3==0:group=allkeys
                else:
                    a,b=(pairs1 if i%2 else pairs2)[i%len(pairs1)];group=contexts[a]+contexts[b]
            out.append((segment,tuple(group[int(j)]for j in rng.integers(len(group),size=size))))
    return out

def audit(arms,keys,ids,places):
    ref=arms['flat'];source=ref.body.dumps();root=seal(ref.gate.issued.root);epoch=ref.gate.issued.epoch;assert all(a.body.dumps()==source and seal(a.gate.issued.root)==root and a.gate.issued.epoch==epoch and a.gate.issued.current()for a in arms.values())
    truth={k:factual(ref.body,_probe(k)).paired for k in keys if factual(ref.body,_probe(k)).paired.rows};rows={}
    panel=route_panel(ref.body,ids,places);kw=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,level_weight=.5);refs=[]
    for r,score in (panel[0],panel[min(2,len(panel)-1)],panel[-1]):refs.append((r,kw|{'max_score':score},ref.propose((r,),**(kw|{'max_score':score}))))
    for m,a in arms.items():
        pos=neg=0;t=perf_counter()
        for i in range(0,len(keys),16):x,y=check(keys[i:i+16],a.gate.issued.read_batch(keys[i:i+16]),truth);pos+=x;neg+=y
        sem=[]
        for r,k,expected in refs:
            got=a.propose((r,),**k);err,eligible=compare_proposals(got,expected);sem.append(dict(status=got.status,eligible=eligible,error=err))
        rows[m]=dict(positive=pos,negative=neg,semantic=sem,ms=(perf_counter()-t)*1e3)
    return rows

def run(seed,n,regime,short=False):
    arms={mode:Arm(mode,seed,n,regime)for mode in MODES};ref=arms['flat'];assert arms['placement'].gate.issued.generation==arms['placement_static'].gate.issued.generation and tuple((p.slots,p.width,p.geo,p.mode,p.payload)for p in arms['placement'].gate.issued.pages)==tuple((p.slots,p.width,p.geo,p.mode,p.payload)for p in arms['placement_static'].gate.issued.pages);cap=max(arms[m].gate.allocation()['combined']for m in ('context','scale','flat'))*13//10+8192
    for a in arms.values():a.gate.combined_budget=cap
    ops,ids=operations(ref,n,seed);ops=ops[:8]+ops[-8:];keys=tuple(key(w,ref.places[w])for w in ref.states)+(key('spare',ref.places[ids[0]]),key('spare',('lab','absent',7)));per=48 if short else 96;batches=schedule(ref.states,ref.places,seed,per=per);interval=len(batches)//len(ops);initial={m:dict(build_ms=a.build_ms,allocation=a.allocation())for m,a in arms.items()};rows=[];rng=np.random.default_rng(seed+221);audits=[dict(index=-1,rows=audit(arms,keys,ids,ref.places))];t0=perf_counter()
    for i,(segment,batch)in enumerate(batches):
        updates={};maintenance={};row={}
        if i%interval==0 and i//interval<len(ops):
            name,op=ops[i//interval]
            for m in MODES:updates[m]=arms[m].update(op)
            audits.append(dict(index=i,source_op=name,rows=audit(arms,keys,ids,ref.places)))
        truth={k:factual(ref.body,_probe(k)).paired for k in batch if factual(ref.body,_probe(k)).paired.rows}
        for mode in rng.permutation(MODES):
            a=arms[mode]
            observe_ms=0.
            if a.controller:_,observe_ms=ms(lambda:a.controller.observe(batch))
            out,t=ms(lambda:a.read(batch));p,q=check(batch,out,truth);touches=len({a.gate.issued.memory._index[k]for k in batch if k in a.gate.issued.memory._index});row[mode]=dict(read_ms=t,history_ms=observe_ms,positive=p,negative=q,pages_touched=touches)
        # Maintenance observes only already supplied request addresses, not
        # returned statuses/content. Exercise explicit transaction afterward.
        mt=arms['placement'].maintain()
        if mt and mt['plan']['status']!='not_due':maintenance['placement']=mt
        if mt and mt.get('migration')and mt['migration']['status']=='migrated':audits.append(dict(index=i,migration=True,rows=audit(arms,keys,ids,ref.places)))
        rows.append(dict(index=i,segment=segment,reads=row,updates=updates,maintenance=maintenance))
        if i%per==per-1:print(seed,segment,[(m,round(sum(x['reads'][m]['read_ms']for x in rows if x['segment']==segment),1),sum(x['reads'][m]['pages_touched']for x in rows if x['segment']==segment))for m in MODES], 'migrations',arms['placement'].controller.stats['migrations'],flush=True)
    return dict(seed=seed,n=n,regime=regime,cap=cap,workload_sha=sha256(encode(batches)).hexdigest(),policy=asdict(POLICY),initial=initial,rows=rows,audits=audits,final={m:a.allocation()for m,a in arms.items()},elapsed_s=perf_counter()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    dev=len(sys.argv)>1 and sys.argv[1]=='dev';out=[];single=None if dev or len(sys.argv)<2 else int(sys.argv[1]);path=Path(__file__).with_name('dev_results.json'if dev else('held_'+str(HELD[single][0])+'.json'if single is not None else'held_results.json'))
    for args in DEV if dev else ((HELD[single],)if single is not None else HELD):out.append(run(*args,short=dev));path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
