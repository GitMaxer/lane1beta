"""Equal-source, full-budget cross-page dictionary controls."""
from pathlib import Path
from time import perf_counter
import json,sys,resource
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.content_search import distance
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_shared_basis_jan01.codec import Policy,key as template_key
from ..purple_shared_basis_jan01.gate import SharedGate
from .gate import IntegerGate
from .fast_gate import FastIntegerGate
from .decoder import IntegerCache
from ..purple_shared_basis_jan01.gate import match
from ..purple_shared_basis_jan01.world import make,operations
MODES=('stock_flat','stock_hkb','flat_lattice','geo_lattice','integer_512k','integer_fast_512k','integer_fast_256k')
DEV=((23921,24,'repeated'),)
HELD=((23931,48,'repeated'),(23933,48,'correlated'),(23937,48,'unstructured'),(23939,96,'correlated'))
P=Path(__file__).parent
class Arm:
    def __init__(self,mode,seed,n,regime):
        self.mode=mode;self.body,self.f,self.p,self.r=make(seed,n,regime);t=perf_counter();self.cache=None
        if mode.startswith('stock'):
            flat=mode=='stock_flat';p=CodecPolicy(('sense',),seed,'flat'if flat else'compact','direct'if flat else'context',n*8192+65536,0 if flat else 256<<10,0 if flat else 128<<10)
            self.g=CompactGate(self.body,p,1<<30);self.cache=None if flat else WalshCache((2<<20)-(384<<10),0,32<<20,backend='numpy')
        elif mode.startswith('integer'):
            p=Policy(('sense',),seed,'geo',True,lattice_bits=40)
            budget,pairs={'integer_512k':(512<<10,96<<10),'integer_fast_512k':(512<<10,96<<10),'integer_fast_256k':(256<<10,64<<10)}[mode]
            self.g=(FastIntegerGate if 'fast'in mode else IntegerGate)(self.body,p,1<<30,budget,pairs)
        else:
            p=Policy(('sense',),seed,'geo'if mode.startswith('geo')else'flat',True,lattice_bits=40)
            self.g=SharedGate(self.body,p,1<<30,2<<20)
        self.build_ms=(perf_counter()-t)*1e3
    def read(self,ks):
        return WalshSession(self.g.issued,self.cache).read_batch(ks)if self.cache else self.g.issued.read_batch(ks)
    def allocation(self):
        a=self.g.allocation()
        return a|dict(cache=self.cache.accounting()if self.cache else a.get('cache',{}),heap=retained(self.g,self.cache))
    def update(self,ops):
        old=self.g.issued;prior_ids={id(p)for p in old.pages};epoch=old.epoch;source=old.source_seal;t=perf_counter();d=self.g.commit(self.g.prepare(old,ops));t1=perf_counter();assert not old.current()
        candidate=self.g.build_candidate(d);t2=perf_counter();new=self.g.issue(candidate,d);end=perf_counter();assert new.current()and old.epoch<new.epoch and old.source_seal!=new.source_seal
        retained_ids=sum(id(p)in prior_ids for p in new.pages)
        return dict(total_ms=(end-t)*1e3,commit_ms=(t1-t)*1e3,build_ms=(t2-t1)*1e3,issue_ms=(end-t2)*1e3,old_epoch=epoch,epoch=new.epoch,old_source=source,source=new.source_seal,old_generation=old.generation,generation=new.generation,old_pages=len(old.pages),new_pages=len(new.pages),retained_pages=retained_ids,metrics=dict(new.metrics))
def check(ks,rows,truth):
    p=n=0
    for k,(s,f)in zip(ks,rows,strict=True):
        if k not in truth:assert f is None;n+=1
        else:assert s=='recovered' and _same_field(f,truth[k]),(k,s);p+=1
    return p,n
def run(seed,n,regime):
    arms={m:Arm(m,seed,n,regime)for m in MODES};ref=arms['stock_flat'];keys=tuple(key(w,ref.p[w])for w in ref.f)+(key('spare',('lab','context-0',7)),)
    cap=max(a.g.allocation()['combined']for a in arms.values())*3//2+8192
    for a in arms.values():a.g.combined_budget=cap
    initial={m:dict(build_ms=a.build_ms,allocation=a.allocation())for m,a in arms.items()};phases=[];rng=np.random.default_rng(seed+991)
    op_list=[('initial',None)]+operations(ref.f,ref.p,ref.r,regime)
    for i,(name,op)in enumerate(op_list):
        updates={}
        if op:
            for m in MODES:updates[m]=arms[m].update(op)
        source=ref.body.dumps();root=ref.g.issued.source_seal;epoch=ref.g.issued.epoch
        assert all(a.body.dumps()==source and a.g.issued.source_seal==root and a.g.issued.epoch==epoch and a.g.issued.current()and a.g.allocation()['combined']<=cap for a in arms.values())
        truth={k:factual(ref.body,_probe(k)).paired for k in keys if factual(ref.body,_probe(k)).paired.rows}
        probe=next(iter(truth.values()));scores={k:distance(probe,f,.5)for k,f in truth.items()}
        panel=[tuple(keys[int(j)]for j in rng.integers(len(keys),size=s))for s in (1,4,16)for _ in range(6)]
        rows={}
        for m in rng.permutation(MODES):
            a=arms[m];pos=neg=0;t=perf_counter();recovered={}
            for start in range(0,len(keys),16):
                ks=keys[start:start+16];v=a.read(ks);x,y=check(ks,v,truth);pos+=x;neg+=y;recovered.update({k:f for k,(s,f)in zip(ks,v,strict=True)if f is not None})
            audit_ms=(perf_counter()-t)*1e3;err=0.
            for k,f in recovered.items():
                expected=scores[k];got=distance(probe,f,.5);assert expected[1:]==got[1:]
                if got[0]is not None:err=max(err,abs(got[0]-expected[0]))
            assert err<1e-8
            times={str(s):[]for s in (1,4,16)};qpos=qneg=0
            for ks in panel:
                t=perf_counter();v=a.read(ks);times[str(len(ks))].append((perf_counter()-t)*1e3);x,y=check(ks,v,truth);qpos+=x;qneg+=y
            info=a.allocation();basis=None
            if m.endswith('lattice')or m.startswith('integer'):
                basis=dict(rare_present=template_key((.77,.16,.07))in{template_key(p)for _,p in a.g.issued.memory.templates},entries=len(a.g.issued.memory.templates))
            rows[m]=dict(positive=pos,negative=neg,semantic=len(recovered),score_error=err,scheduled_positive=qpos,scheduled_negative=qneg,audit_ms=audit_ms,times=times,allocation=info,basis=basis)
        if name=='retire_anchor_16':
            assert all(not rows[m]['basis']['rare_present'] for m in ('geo_lattice','flat_lattice','integer_512k','integer_fast_512k','integer_fast_256k'))
        # Separate exact compatibility diagnostic on prior dense-lattice
        # carrier bytes: no source fallback and no re-encoding.
        prior=arms['geo_lattice'].g.issued;cache=IntegerCache(512<<10,96<<10);compat=dict(pages=0,refused=0,fields=0,refused_fields=0,modes={});t=perf_counter()
        for page in prior.pages:
            v=page.decode(prior.memory.policy,prior.memory.templates,cache);label=str(page.mode);z=compat['modes'].setdefault(label,dict(ok=0,refused=0))
            if v is None:compat['refused']+=1;compat['refused_fields']+=len(page.slots);z['refused']+=1;continue
            assert all(match(f,truth[k],prior.memory.policy)for k,f in v.items())
            compat['pages']+=1;compat['fields']+=len(v);z['ok']+=1
        compat['ms']=(perf_counter()-t)*1e3;compat['cache']=cache.accounting()
        compat['same_generation']={m:arms[m].g.issued.generation==prior.generation for m in MODES if m.startswith('integer')}
        phases.append(dict(phase=name,epoch=epoch,source=root,updates=updates,rows=rows,compatibility=compat));print(seed,name,[(m,rows[m]['allocation']['m_wire'],round(rows[m]['audit_ms'],1),updates.get(m,{}).get('retained_pages'))for m in MODES],compat['same_generation'],flush=True)
    return dict(seed=seed,n=n,regime=regime,cap=cap,initial=initial,phases=phases,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='dev':x=run(*DEV[0]);f='fast_dev.json'
    else:x=run(*HELD[int(arg)]);f='fast_held_'+str(x['seed'])+'.json'
    (P/f).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
