"""Fresh immutable-cap exact mixed codec qualification, real source workload.
Tight true acquisition and separate long source churn cap frozen from W51 dev.
A pending arm is retired from subsequent source writes, never replayed/resized.
"""
from pathlib import Path
from time import perf_counter_ns,perf_counter
from collections import Counter
import json,sys,resource,random
from hashlib import sha256
from ..hkb.hybrid_benchmark import key
from ..hkb.lattice import Field
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,CodecPolicy
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import match
from ..purple_native_adic_source_jan01.gate import TransportGate as PriorCompact
from ..purple_native_adic_source_jan01.read import Reader as PriorReader
from ..purple_direct_transport_jan01.gate import TransportGate as FastGate
from ..purple_direct_transport_jan01.read import Reader as FastReader
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_transport_memory_jan01.test_transport import original_wire,raw_count
from .gate import TransportGate
from .read import Reader,TOTAL
P=Path(__file__).parent
MODES=('mixed','matched_compact','prior_compact','w44_fast','flat','stock_flat')
LONG_SLACK=56<<10 # frozen from previous W51 development: compact final vs W44 initial 55,742/57,309/55,605B; W44 56,821/58,934/59,187B.
TIGHT_SLACK=2048
class Arm:
 def __init__(self,m,seed,n,regime,c,cap):
    self.mode=m;self.owner,self.f,self.p,self.r=make(seed,n,regime,c);self.reader=None;self.geo=m not in('flat','stock_flat');self.transport=m!='stock_flat';self.cap=cap;t=perf_counter();pol=Policy(('sense',),seed,'geo'if self.geo else'flat',True,lattice_bits=40)
    if m in('mixed','matched_compact'):
        self.g=TransportGate(self.owner,pol,cap,'adic',mixed=m=='mixed');self.reader=Reader(self.g)
    elif m=='prior_compact':
        self.g=PriorCompact(self.owner,pol,cap,'adic',cache_budget=TOTAL-(192<<10),basis_budget=192<<10,basis_storage='zlib',read_mode='cached',restore_mode='native');self.reader=PriorReader(self.g)
    elif m=='w44_fast':
        self.g=FastGate(self.owner,pol,cap,'geo',cache_budget=TOTAL,pair_budget=0,read_mode='bitset');self.reader=FastReader(self.g,32)
    elif m=='flat':
        self.g=FastGate(self.owner,pol,cap,'generic',cache_budget=0,pair_budget=0,read_mode='bitset')
    else:
        PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(('sense',),seed,representation='flat',locality='direct'),cap)
    self.build_ms=(perf_counter()-t)*1e3
 def current(self):return self.g.issued.current()and self.g.pending is None
 def cold(self):
    if self.reader:self.reader.cold()
 def read(self,ks):
    assert self.current();x=self.g.issued;fast=0
    if self.transport:
        fast=sum(k in x.memory._index and x.pages[x.memory._index[k]].kind!='adic8'for k in ks)
    t=perf_counter();out=self.reader.read_batch(x,ks)if self.reader else x.read_batch(ks);return out,(perf_counter()-t)*1e3,fast
 def update(self,ops):
    assert self.current();g=self.g;old=g.issued;n=len(self.owner._journal);pins={id(p):getattr(p,'auth_pin',getattr(p,'pin',None))for p in old.pages};t=perf_counter();u=self.reader.controlled(lambda:g.write(ops))if self.reader else g.write(ops);ms=(perf_counter()-t)*1e3
    assert len(self.owner._journal)-n==len(ops)and not old.current()and g.combined_budget==self.cap
    state=u.status;resume_ms=None
    if state=='source_committed_memory_pending':
        assert g.pending is not None
        k=old.pages[0].slots[0].key;v=self.reader.read_batch(old,(k,))if self.reader else old.read_batch((k,));assert v==(('stale_or_pending',None),)
        t=perf_counter();w=self.reader.controlled(g.resume)if self.reader else g.resume();resume_ms=(perf_counter()-t)*1e3;assert len(self.owner._journal)-n==len(ops)and g.combined_budget==self.cap;state=w.status
    assert state in('source_committed_memory_pending','source_and_memory_current')
    if self.current():
        assert state=='source_and_memory_current'and g.allocation()['combined']<=self.cap
        for p in g.issued.pages:
            if id(p)in pins:assert getattr(p,'auth_pin',getattr(p,'pin',None))==pins[id(p)]
    else:assert state=='source_committed_memory_pending'
    return dict(ms=ms,resume_ms=resume_ms,status=state,writes=len(ops),epoch=self.owner._atlas.epoch,source_sha=sha256(self.owner.dumps()).hexdigest(),current=self.current(),metrics=dict(g.issued.metrics)if self.current()else{},combined=g.allocation()['combined'],journal_delta=len(self.owner._journal)-n)
 def allocation(self):
    g=self.g;a=g.allocation();x=g.issued;r=self.reader.accounting()if self.reader else{};geo=r.get('combined_aux_actual',r.get('pool',{}).get('actual_aux_heap',0));charge=r.get('combined_aux_charged',r.get('pool',{}).get('charged',0));kinds=Counter(getattr(p,'kind','stock')for p in x.pages)
    assert geo<=charge<=TOTAL if self.reader else geo==0
    return dict(current=self.current(),epoch=self.owner._atlas.epoch,generation=x.generation,combined=a['combined'],source=a['total'],m_wire=a['m_wire'],kinds=dict(kinds),joint_aux_actual=geo,joint_aux_charge=charge,retained=retained(g,self.reader,None),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,planner=g.meta.accounting()if hasattr(g,'meta')else{},stats={k:v for k,v in getattr(g,'stats',{}).items()if k.startswith(('planner','source_native','native_encoder','source_proofs','direct_digest','commit_calls','issue_calls'))})
def initial_cap(seed,n,regime,c,slack):
    o,*_=make(seed,n,regime,c);p=Policy(('sense',),seed,'geo',True,lattice_bits=40);g=FastGate(o,p,4<<20,'geo',cache_budget=TOTAL,pair_budget=0,read_mode='bitset');return g.allocation()['combined']+slack
def run(seed,n,regime,c,tight):
    cap=initial_cap(seed,n,regime,c,TIGHT_SLACK if tight else LONG_SLACK);arms={m:Arm(m,seed,n,regime,c,cap)for m in MODES};ref=arms['matched_compact'];rng=random.Random(seed);stages=[];updates=[];audits=[]
    def active():return {m:a for m,a in arms.items()if a.current()}
    def audit(name):
        aa=active()
        if not aa:return
        g0=next(iter(aa.values())).g;assert all(a.owner.dumps()==g0.owner.dumps()and a.g.issued.source_seal==g0.issued.source_seal and a.g.issued.epoch==g0.issued.epoch for a in aa.values());geos=[a for a in aa.values()if a.geo];t=perf_counter_ns()
        if geos:
            prior=original_wire(geos[0].g.issued);assert all(original_wire(a.g.issued)==prior for a in geos)
        audits.append(dict(phase=name,active=list(aa),geo_exact_original=len(geos),audit_ms=(perf_counter_ns()-t)/1e6))
    def query(name,groups,cold=False):
        aa=active()
        if not aa:return
        if cold:
            for a in aa.values():a.cold()
        audit(name);times=Counter();fast=Counter();pos=Counter();neg=Counter();logs=[]
        for ks in groups:
            out={};ms={};fs={}
            for m in rng.sample(list(aa),len(aa)):
                v,t,f=aa[m].read(ks);out[m]=v;ms[m]=t;fs[m]=f;times[m]+=t;fast[m]+=f;pos[m]+=sum(s=='recovered'for s,_ in v);neg[m]+=sum(s!='recovered'for s,_ in v)
            refm=next((m for m in ('matched_compact','mixed','prior_compact','w44_fast','flat')if m in out),next(iter(out)))
            for m,v in out.items():
                for k,(s,f),(a,b)in zip(ks,v,out[refm],strict=True):
                    assert s==a,(name,m,k,s,a)
                    if s=='recovered':
                        if m=='stock_flat'or refm=='stock_flat':assert _same_field(f,b)
                        else:assert f.rows==b.rows,(name,m,k)
                        truth=factual(aa[m].owner,_probe(k)).paired
                        if m=='stock_flat':assert _same_field(f,truth)
                        else:assert match(f,truth,aa[m].g.policy)
            logs.append(dict(n=len(ks),positive=sum(s=='recovered'for s,_ in out[refm]),ms=ms,fast_requests=fs))
        stages.append(dict(phase=name,queries=logs,ms=dict(times),fast_requests=dict(fast),positive=dict(pos),negative=dict(neg),allocation={m:a.allocation()for m,a in aa.items()}));print(seed,'tight'if tight else'long',name,{m:round(v,1)for m,v in times.items()},flush=True)
    def update(name,ops):
        aa=active()
        if not aa:return
        rows={m:aa[m].update(ops)for m in rng.sample(list(aa),len(aa))};assert len({r['source_sha']for r in rows.values()})==1;updates.append(dict(phase=name,arms=rows));audit('write:'+name)
        print(seed,name,'writes',{m:(round(v['ms'],1),v['status'],v['combined'])for m,v in rows.items()},flush=True)
    x=ref.g.issued;allk=tuple(x.memory._index);hp=tuple(p.slots[0].key for p in sorted(x.pages,key=lambda p:(-p.width,-sum(p.metadata(x.memory.policy)[2]),p.slots[0].key)));hp=hp[:max(3,min(8,len(hp)))];ids=list(ref.f);spare=key('spare',ref.p[ids[3]]);victim=key(ids[-1],ref.p[ids[-1]]);missing=key('spare',('lab','absent',7))
    def workload(prefix):
        query(prefix+'cold16',[(k,)for k in rng.sample(allk,min(16,len(allk)))],prefix=='initial:')
        query(prefix+'hot1',[(hp[0],)]*32);query(prefix+'hot3',[(hp[i%min(3,len(hp))],)for i in range(32)]);query(prefix+'mixed16',[tuple(rng.sample(allk,min(16,len(allk))))for _ in range(4)])
    workload('initial:')
    if tight:
        loc=ref.p[ids[3]];small=Field(tuple(ref.f[ids[3]].rows[:14]));ops=tuple(Write(write_packet('spare',z,small,loc,0),None)for z in ('red','blue'));update('qualified_new14',ops);workload('post_acquisition:')
        aa=active();current_geo=next((a for a in aa.values()if a.geo),None)
        if current_geo is not None:
            ks=tuple(current_geo.g.issued.memory._index);query('all_old_plus_new',[ks[i:i+128]for i in range(0,len(ks),128)])
            weak=(Write(write_packet('spare','green',small,loc,0),None),);update('source_only_reinforce',weak);query('post_reinforce',[(hp[0],spare,missing)]*8)
    else:
        for i,(name,warm,ops) in enumerate(schedule(ref.f,ref.p,ref.r)):
            if not any(a.geo for a in active().values()):break
            hot=hp[(i//5)%len(hp)];query('warm:'+name,[(hot,)]*4+[tuple(rng.sample(allk,min(4,len(allk))))]);update(name,ops)
            query('post:'+name,[(warm,spare,victim,missing),tuple(rng.sample(allk,min(4,len(allk)))),(hot,),(hot,)])
        aa=active();g0=next((a for a in aa.values()if a.geo),None)
        if g0 is not None:
            final=tuple(g0.g.issued.memory._index);query('complete_final',[final[i:i+128]for i in range(0,len(final),128)])
    no_raw={m:raw_count(a.g)for m,a in arms.items()if a.transport};assert not any(no_raw.values())
    return dict(seed=seed,n=n,regime=regime,context_size=c,tight=tight,cap=cap,slack=TIGHT_SLACK if tight else LONG_SLACK,status='complete',build_ms={m:a.build_ms for m,a in arms.items()},stages=stages,updates=updates,audits=audits,final={m:a.allocation()for m,a in arms.items()},no_raw_M_reachable=no_raw)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);tight=bool(int(sys.argv[5]));d=run(seed,n,regime,c,tight);(P/f'result_{seed}.json').write_text(json.dumps(d,indent=2)+'\n');print('done',seed,flush=True)
