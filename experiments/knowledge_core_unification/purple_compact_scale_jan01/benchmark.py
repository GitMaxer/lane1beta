"""Independent large owners, exact source and long churn. No runtime/GPU."""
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
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_issued_jan01.benchmark import route_panel
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate,combined_cost
from ..purple_compact_sole_jan01.benchmark import compare_proposals
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from ..purple_compact_structure_jan01.gate import StructuralGate
from ..purple_compact_structure_jan01.session import StructuralSession
from ..purple_compact_structure_jan01.benchmark import Arm,ms,check,structural_cap
from .gate import ScaleGate
from .session import ScaleSession
from .planner import ScalePolicy
WORLDS=((22551,128,'dense'),(22563,256,'mixed'),(22557,512,'skew'))
POLICY=ScalePolicy()
class ScaleArm(Arm):
    def __init__(self,mode,seed,n,regime):
        self.mode=mode;self.body,self.states,self.places,self.receipts=make(seed,n,regime);self.seed=seed
        self.policy=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else 'context'if mode=='context'else'sticky',structural_cap(n,regime),256<<10,128<<10)
        cls=ScaleGate if mode=='scale'else StructuralGate if mode=='wave11'else CompactGate
        self.gate,self.build_ms=ms(lambda:cls(self.body,self.policy,2**30,POLICY)if mode=='scale'else cls(self.body,self.policy,2**30))
        self.cache=None if mode=='flat'else WalshCache(1664<<10,0,32<<20,backend='numpy')
    def reader(self):return self.gate.issued if self.cache is None else (ScaleSession if self.mode=='scale'else StructuralSession if self.mode=='wave11'else WalshSession)(self.gate.issued,self.cache)
    def update(self,operations,*,cap_probe=False):
        g=self.gate;old=g.issued;original_cap=g.combined_budget;initial_wire=g.allocation()['combined'];delta,cms=ms(lambda:g.commit(g.prepare(old,operations)));assert not old.current()
        assert g.read(read_packet('duplicate',place=self.places['duplicate'])).geometry['status']=='pending_memory'
        expected=records(delta.root);unchanged={id(p)for p in old.pages if all(s.key in expected and tuple(expected[s.key])==(hex(s.mask),s.proof)for s in p.slots)}
        candidate,bms=ms(lambda:g.build_candidate(delta));probe=None
        if cap_probe:
            # User's existing hard budget is never silently expanded. Force the
            # actual prior exact durable cap and explicitly retry the old open cap.
            need=combined_cost(candidate,g.incidence,delta.root)['combined'];assert need>initial_wire
            t=perf_counter()
            try:g.issue(candidate,delta,budget=initial_wire)
            except ValueError:pass
            else:raise AssertionError('cap accepted over-budget issuance')
            assert g.pending is delta and g.issued is old and not old.current()and old.read_batch((key('duplicate',self.places['duplicate']),))[0][1]is None and g.combined_budget==original_cap
            probe=dict(prior_exact_cap=initial_wire,required=need,refused=True,refusal_ms=(perf_counter()-t)*1e3,explicit_retry_cap=original_cap)
        new,ims=ms(lambda:g.issue(candidate,delta,budget=original_cap));assert new.current()and not old.current()
        reused={id(p)for p in new.pages}&{id(p)for p in old.pages};assert reused<=unchanged
        if self.mode in ('scale','wave11')and not candidate.stats['global_fallback']:
            absorbed=set(candidate.stats.get('absorbed_page_seals',()));actual={id(p)for p in old.pages if p.seal in absorbed};assert len(actual)==len(absorbed)and actual<=unchanged and reused==unchanged-actual
        return dict(commit_ms=cms,build_ms=bms,issue_ms=ims,total_ms=cms+bms+ims,unchanged=len(unchanged),reused=len(reused),metrics=dict(new.metrics),plan=dict(candidate.stats),cap_probe=probe)
    def layout(self):
        m=self.gate.issued.memory;l=super().layout();counts=[sum(s.mask.bit_count()for s in p.slots)/p.width*4 for p in m.pages];slots=[len(p.slots)for p in m.pages]
        l['occupancy']=dict(min=min(counts),median=median(counts),max=max(counts),mean=float(np.mean(counts)),slots_min=min(slots),slots_median=median(slots),slots_max=max(slots))
        if self.mode in ('scale','wave11'):l['planner']=self.gate.geometry.accounting()
        return l

def operations(ref,n,seed):
    ids=[w for w in ref.states if w!='duplicate'];states={w:dict(s)for w,s in ref.states.items()};rev={w:0 for w in ids};out=[]
    for i in range(24):
        # 8 geographically separated addresses; each sees growth, correction,
        # shrink after previous legitimate revision. Never uses read outcomes.
        w=ids[((i//3)*max(1,n//8))%n];s=dict(states[w]);prior=rev[w]
        if i%3==0 and len(s)<64:s[next(j for j in range(64)if j not in s)]=(.2,.3,.5)
        elif i%3==2 and len(s)>1:del s[sorted(s)[-1]]
        else:s={j:(p[1],p[2],p[0])for j,p in s.items()}
        rev[w]+=1;states[w]=s;op=tuple(Write(report('obs-'+w,g,w,s,revision=rev[w],place=ref.places[w]),prior)for g in ('red','blue'));out.append((f'{i:02d}-revise-{w}',op))
    targets=[w for w in reversed(ids)if rev[w]==0][:3]
    for w in targets:out.append(('revoke-'+w,tuple(Revoke(r)for r in ref.receipts[w])))
    out.append(('single_witness',(Write(report('obs-spare','red','spare',states[ids[0]],place=ref.places[ids[0]]),None),)))
    out.append(('qualify_spare',(Write(report('obs-spare','blue','spare',states[ids[0]],place=ref.places[ids[0]]),None),)))
    for w in targets:out.append(('reacquire-'+w,tuple(Write(report('obs-new-'+w,g,w,states[w],place=ref.places[w]),None)for g in ('red','blue'))))
    return out,ids

def run(seed,n,regime,modes=('context','scale','flat'),limit=None):
    t=perf_counter();arms={}
    for mode in modes:
        print(seed,'building',mode,flush=True);arms[mode]=ScaleArm(mode,seed,n,regime);print(seed,'built',mode,round(arms[mode].build_ms,2),arms[mode].gate.allocation()['combined'],flush=True)
    ref=arms['flat'];ops,ids=operations(ref,n,seed);keys=tuple(key(w,ref.places[w])for w in ref.states)+(key('spare',ref.places[ids[0]]),key('spare',('lab','missing',7)))
    # Absolute cap computed solely from context + flat controls, not scale outcomes.
    ctl=arms.get('context');cap=max(ref.gate.allocation()['combined'],ctl.gate.allocation()['combined']if ctl else ref.gate.allocation()['combined'])*13//10+16384
    if ctl is None:
        # Standalone sticky pair receives immutable cap from completed main panel.
        import os
        cap=int(os.environ.get('SCALE_FIXED_CAP',cap))
    for a in arms.values():assert a.gate.allocation()['combined']<=cap;a.gate.combined_budget=cap
    builds={m:dict(ms=a.build_ms,layout=a.layout(),stats=dict(a.gate.issued.memory.stats))for m,a in arms.items()};phases=[]
    if limit is not None:ops=ops[:limit]+ops[-8:]
    for phase,operations_ in [('initial',None)]+ops:
        updates={};old={m:(a.gate.issued.generation,a.gate.issued.epoch,seal(a.gate.issued.root))for m,a in arms.items()}
        if operations_ is not None:
            for m,a in arms.items():updates[m]=a.update(operations_,cap_probe=phase=='single_witness')
        if phase=='single_witness':assert all(a.gate.issued.generation==old[m][0]and a.gate.issued.epoch>old[m][1]and seal(a.gate.issued.root)==old[m][2]for m,a in arms.items())
        source=ref.body.dumps();root=seal(ref.gate.issued.root);epoch=ref.gate.issued.epoch
        assert all(a.body.dumps()==source and seal(a.gate.issued.root)==root and a.gate.issued.epoch==epoch and a.gate.allocation()['combined']<=cap and set(a.gate.issued.memory._index)==set(records(a.gate.issued.root))for a in arms.values())
        truth={k:factual(ref.body,_probe(k)).paired for k in keys if factual(ref.body,_probe(k)).paired.rows}
        rows={m:dict(audit_positive=0,audit_negative=0,audit_ms=0.,positive=0,negative=0,read_ms=0.,proposal_ms=0.,batch_times={},semantic=[])for m in arms}
        # Full source inventory audit each phase on uncached exact issuer; no timed cache warmed.
        for m,a in arms.items():
            for start in range(0,len(keys),32):
                batch=keys[start:start+32];read,tt=ms(lambda:a.gate.issued.read_batch(batch));p,q=check(batch,read,truth);rows[m]['audit_positive']+=p;rows[m]['audit_negative']+=q;rows[m]['audit_ms']+=tt
        rng=np.random.default_rng(seed+len(phases)*101);context=sorted({k[1]for k in keys});hot=context[(len(phases)//4)%len(context)];local=[k for k in keys if k[1]==hot]
        for i in range(12):
            size=(1,4,16)[i%3];group=local if i%2 and local else keys;batch=tuple(group[int(j)]for j in rng.integers(len(group),size=size))
            for m in rng.permutation(modes):
                value,tms=ms(lambda:arms[m].read(batch));p,q=check(batch,value,truth);r=rows[m];r['positive']+=p;r['negative']+=q;r['read_ms']+=tms;r['batch_times'].setdefault(str(size),[]).append(tms)
        panel=route_panel(ref.body,ids,ref.places);selected=sorted(set((0,min(2,len(panel)-1),len(panel)-1)))
        for idx in selected:
            route,maxscore=panel[idx];kw=dict(top_k=16,max_pages=256,min_coverage=.5,min_margin=.01,max_score=maxscore,level_weight=.5);reference=ref.propose((route,),**kw)
            for m,a in arms.items():
                value,tms=ms(lambda:a.propose((route,),**kw));err,eligible=compare_proposals(value,reference);rows[m]['proposal_ms']+=tms;rows[m]['semantic'].append(dict(status=value.status,eligible=eligible,error=err))
        # Exact full Gram occupancy/condition at every phase, outside timed workload.
        for m,a in arms.items():rows[m]['layout']=a.layout()
        phases.append(dict(phase=phase,updates=updates,rows=rows,epoch=epoch,source_root=root,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(seed,phase,[(m,rows[m]['layout']['pages'],round(rows[m]['read_ms'],2),round(updates.get(m,{}).get('total_ms',0),2))for m in modes],flush=True)
        # Preserve partial completed phases if compute limit arrives.
        tag='main'if 'scale'in modes else 'sticky'if 'sticky'in modes else 'wave11';import os
        target=Path(__file__).with_name(f'{os.environ.get("SCALE_OUTPUT_PREFIX",tag)}_{seed}.json')
        target.write_text(json.dumps(dict(seed=seed,n=n,regime=regime,cap=cap,layout_budget=structural_cap(n,regime),policy=asdict(POLICY),modes=modes,builds=builds,phases=phases,elapsed_s=perf_counter()-t,complete=False),indent=2,allow_nan=False)+'\n')
    result=dict(seed=seed,n=n,regime=regime,cap=cap,layout_budget=structural_cap(n,regime),policy=asdict(POLICY),modes=modes,builds=builds,phases=phases,elapsed_s=perf_counter()-t,complete=True);target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result
if __name__=='__main__':
    ix=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else'main';limit=int(sys.argv[3])if len(sys.argv)>3 else None
    import os
    seed,n,regime=WORLDS[ix];seed=int(os.environ.get('SCALE_SEED_OVERRIDE',seed))
    run(seed,n,regime,modes=('context','scale','flat')if mode=='main'else('sticky','flat')if mode=='sticky'else('wave11','flat'),limit=limit)
