"""Frozen structural comparison under matched source and layout budgets."""
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
from dataclasses import asdict
import json,sys,resource
import numpy as np
from ..hkb.bound_world import report,read_packet
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe,values
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_issued_jan01.benchmark import route_panel
from ..purple_compact_sole_jan01.carrier import CodecPolicy,raw_cost
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import WalshCache,Layout,PairCache,exact_gram
from ..purple_compact_walsh_jan01.session import WalshSession
from .gate import StructuralGate
from .session import StructuralSession
from .planner import PlanPolicy
MODES=('sticky','context','adaptive','flat')
DEV=((22391,36,'skew'),(22393,36,'mixed'),(22397,18,'dense'))
HELD=((22331,72,'skew'),(22337,48,'mixed'),(22339,24,'dense'))
POLICY=PlanPolicy()
def ms(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def structural_cap(n,regime):return n*(1800 if regime=='dense'else 520)+8192
class Arm:
    def __init__(self,mode,seed,n,regime):
        self.mode=mode;self.body,self.states,self.places,self.receipts=make(seed,n,regime);self.seed=seed
        self.policy=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else 'sticky'if mode=='adaptive'else mode,structural_cap(n,regime),256<<10,128<<10)
        self.gate,self.build_ms=ms(lambda:StructuralGate(self.body,self.policy,2**30,POLICY)if mode=='adaptive'else CompactGate(self.body,self.policy,2**30))
        # Equal *total* retained modeled geometry cache: 384KiB planner + 1.625MiB decoder.
        self.cache=None if mode=='flat'else WalshCache(1664<<10,0,32<<20,backend='numpy')
    def reader(self):return self.gate.issued if self.cache is None else (StructuralSession if self.mode=='adaptive' else WalshSession)(self.gate.issued,self.cache)
    def read(self,ks):return self.reader().read_batch(ks)
    def propose(self,rs,**kw):return self.gate.propose(rs,**kw)if self.cache is None else self.reader().propose(rs,**kw)
    def update(self,operations):
        g=self.gate;old=g.issued;delta,cms=ms(lambda:g.commit(g.prepare(old,operations)));assert not old.current()
        assert g.read(read_packet('duplicate',place=self.places['duplicate'])).geometry['status']=='pending_memory'
        expected=records(delta.root)
        # Descriptor values may be tuple with list wire; use direct normalized comparison.
        unchanged={id(p)for p in old.pages if all(s.key in expected and tuple(expected[s.key])==(hex(s.mask),s.proof)for s in p.slots)}
        candidate,bms=ms(lambda:g.build_candidate(delta));new,ims=ms(lambda:g.issue(candidate,delta));assert new.current()and not old.current()
        reused={id(p)for p in new.pages}&{id(p)for p in old.pages}
        assert reused<=unchanged,(self.mode,'stale page reused')
        if self.mode=='adaptive'and not candidate.stats['global_fallback']:assert reused==unchanged,(self.mode,'unrelated pages rebuilt')
        return dict(commit_ms=cms,build_ms=bms,issue_ms=ims,total_ms=cms+bms+ims,unchanged=len(unchanged),reused=len(reused),metrics=dict(new.metrics),plan=dict(candidate.stats))
    def layout(self):
        m=self.gate.issued.memory;count=Counter();conds=[];raw=0;mix=0
        for p in m.pages:
            count[str(p.width)+':'+p.geo]+=1;mix+=len({s.key[1]for s in p.slots})-1
            if p.geo!='flat':
                l=Layout.from_page(p,False);g=exact_gram(l,PairCache(0)).astype(float)/l.rows;ev=np.linalg.eigvalsh(g);lo=float(ev[0]);hi=float(ev[-1]);lo=min(lo,1)if p.geo=='hybrid'else lo;hi=max(hi,1)if p.geo=='hybrid'else hi;conds.append(float(np.sqrt(hi/lo)));raw+=raw_cost(p.slots,p.width,p.geo)
        return dict(pages=len(m.pages),counts=dict(count),cross_context_sum=mix,condition_max=max(conds,default=1.),condition_median=median(conds)if conds else 1.,raw_structural_bytes=raw,allocation=self.gate.allocation(),cache=self.cache.accounting()if self.cache else {},planner=self.gate.geometry.accounting()if self.mode=='adaptive'else {})

def mutations(ref,n,seed):
    ids=[w for w in ref.states if w!='duplicate'];rng=np.random.default_rng(seed+703);states={w:dict(s)for w,s in ref.states.items()};rev={w:0 for w in ids};out=[]
    for i in range(12):
        # Repeated localized mask growth/shrink and value updates, then workload shift.
        w=ids[(i//3*max(1,n//4)+(i%3))%n];s=dict(states[w]);prior=rev[w]
        if i%3==0 and len(s)<64:s[next(j for j in range(64)if j not in s)]=(.2,.3,.5)
        elif i%3==1 and len(s)>1:del s[sorted(s)[-1]]
        else:s={j:(p[1],p[2],p[0])for j,p in s.items()}
        rev[w]+=1;states[w]=s;op=tuple(Write(report('obs-'+w,g,w,s,revision=rev[w],place=ref.places[w]),prior)for g in ('red','blue'));out.append((f'{i:02d}-revise-{w}',op))
    untouched=next(w for w in reversed(ids)if rev[w]==0);out.append(('revoke',tuple(Revoke(r)for r in ref.receipts[untouched])))
    out.append(('single_witness',(Write(report('obs-spare','red','spare',states[ids[0]],place=ref.places[ids[0]]),None),)))
    out.append(('qualify_spare',(Write(report('obs-spare','blue','spare',states[ids[0]],place=ref.places[ids[0]]),None),)))
    out.append(('reacquire',tuple(Write(report('obs-new-'+untouched,g,untouched,states[untouched],place=ref.places[untouched]),None)for g in ('red','blue'))))
    return out,ids

def check(keys,out,truth):
    pos=neg=0
    for k,(st,f) in zip(keys,out,strict=True):
        if k not in truth:assert f is None;neg+=1
        else:assert st=='recovered'and _same_field(f,truth[k]),(k,st);pos+=1
    return pos,neg

def run(seed,n,regime,short=False):
    arms={mode:Arm(mode,seed,n,regime)for mode in MODES};ref=arms['flat'];ops,ids=mutations(ref,n,seed)
    # Common absolute cap derived only from source+fixed-control initial storage,
    # not adaptive outcomes; 40% transaction headroom fixed before mutations.
    cap=max(arms[m].gate.allocation()['combined']for m in ('sticky','context','flat'))*14//10+8192
    for a in arms.values():assert a.gate.allocation()['combined']<=cap;a.gate.combined_budget=cap
    keys=tuple(key(w,ref.places[w])for w in ref.states)+(key('spare',ref.places[ids[0]]),key('spare',('lab','missing',7)))
    builds={m:dict(ms=a.build_ms,layout=a.layout(),stats=dict(a.gate.issued.memory.stats))for m,a in arms.items()};phases=[]
    if short:ops=ops[:3]+ops[-4:]
    for phase,operations in [('initial',None)]+ops:
        updates={};old={m:(a.gate.issued.generation,a.gate.issued.epoch,seal(a.gate.issued.root))for m,a in arms.items()}
        if operations is not None:
            for m,a in arms.items():updates[m]=a.update(operations)
        if phase=='single_witness':assert all(a.gate.issued.generation==old[m][0]and a.gate.issued.epoch>old[m][1]and seal(a.gate.issued.root)==old[m][2]for m,a in arms.items())
        assert all(a.body.dumps()==ref.body.dumps()and seal(a.gate.issued.root)==seal(ref.gate.issued.root)and a.gate.issued.epoch==ref.gate.issued.epoch and a.gate.allocation()['combined']<=cap for a in arms.values())
        truth={k:factual(ref.body,_probe(k)).paired for k in keys if factual(ref.body,_probe(k)).paired.rows}
        # Independent audit cache; does not affect timed cache or plan.
        rows={m:dict(audit_positive=0,audit_negative=0,positive=0,negative=0,read_ms=0.,proposal_ms=0.,batch_times={},semantic=[])for m in arms}
        for m,a in arms.items():
            for start in range(0,len(keys),16):
                batch=keys[start:start+16];p,q=check(batch,a.gate.issued.read_batch(batch),truth);rows[m]['audit_positive']+=p;rows[m]['audit_negative']+=q
        rng=np.random.default_rng(seed+len(phases)*101);context=sorted({k[1]for k in keys});hot=context[(len(phases)//4)%len(context)];local=[k for k in keys if k[1]==hot]
        for i in range(24):
            size=(1,4,16)[i%3];group=local if i%2 and local else keys;batch=tuple(group[int(j)]for j in rng.integers(len(group),size=size))
            for m in rng.permutation(MODES):
                value,t=ms(lambda:arms[m].read(batch));p,q=check(batch,value,truth);r=rows[m];r['positive']+=p;r['negative']+=q;r['read_ms']+=t;r['batch_times'].setdefault(str(size),[]).append(t)
        panel=route_panel(ref.body,ids,ref.places);selected=sorted(set((0,min(2,len(panel)-1),len(panel)-1)))
        for idx in selected:
            route,maxscore=panel[idx];kw=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5);reference=ref.propose((route,),**kw)
            for m,a in arms.items():
                value,t=ms(lambda:a.propose((route,),**kw));err,eligible=compare_proposals(value,reference);rows[m]['proposal_ms']+=t;rows[m]['semantic'].append(dict(status=value.status,eligible=eligible,error=err))
        for m,a in arms.items():rows[m]['layout']=a.layout()
        phases.append(dict(phase=phase,updates=updates,rows=rows,epoch=ref.gate.issued.epoch,source_root=seal(ref.gate.issued.root),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,phase,[(m,rows[m]['layout']['pages'],round(rows[m]['read_ms'],2),round(updates.get(m,{}).get('total_ms',0),2))for m in MODES],flush=True)
    return dict(seed=seed,n=n,regime=regime,cap=cap,layout_budget=structural_cap(n,regime),policy=asdict(POLICY),builds=builds,phases=phases)
if __name__=='__main__':
    dev=len(sys.argv)>1 and sys.argv[1]=='dev';out=[];target=Path(__file__).with_name('dev_results.json'if dev else 'held_results.json')
    for args in DEV if dev else HELD:
        out.append(run(*args,short=dev));target.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
