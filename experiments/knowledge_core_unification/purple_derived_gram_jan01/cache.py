"""Derived exact Gram/full factor or incremental control under same source M.
All geometry-only metadata bounded, exact digest/column identity; fallback
actual full Gram on any structural or digest mismatch, then original proof.
"""
from collections import Counter,OrderedDict
from threading import get_ident
from time import perf_counter_ns
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import IntegerCache,Layout,Factor,Forward,Inverse,work_model
from ..purple_shared_basis_jan01.codec import layout_key
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_incremental_factor_jan01.cache import Cache as PriorCache,Pool as PriorPool,GuardedPair,MAX_EDIT,MAX_BOUNDS
from ..purple_incremental_factor_jan01.factor import Bounds,full,overlap,incremental
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .gram import Proof,issue,derive,direct_gram
MODES=('full','incremental','derived_full','derived_incremental','adaptive_full')
class CheckedInverse:
    def __init__(self,f,b,z,cache):self.f=f;self.b=b;self.z=z;self.cache=cache
    def __matmul__(self,raw):
        try:return Inverse(self.f,self.cache)@raw
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            if self.b.kind!='incremental'and self.z.kind!='derived':raise
            c=self.cache;c.manager.guard();c.stats['proof_fallback']+=1;t=perf_counter_ns();l=self.f.layout;need=2*work_model(l);require(need<=c.work,'proof fallback combined work');c.stats['proof_fallback_work_peak']=max(c.stats['proof_fallback_work_peak'],need);G=c.full_gram(l);f,b=full(l,G);z=issue(f,b,G);c.replace(l.signature,f,b,z);c.stats['proof_fallback_ns']+=perf_counter_ns()-t;return Inverse(f,c)@raw
class Cache(PriorCache):
    def __init__(self,budget,pair_budget,work,mode='derived_full',audit=False,max_edit=MAX_EDIT,eligible=()):
        super().__init__(budget,pair_budget,work,enabled=mode!='full',max_edit=max_edit);require(mode in MODES and type(audit)is bool and type(eligible)is tuple and all(type(x)is tuple and len(x)==2 and x[0]in(256,512)and x[1]in('delete','restore')for x in eligible),'explicit detached Gram mode');self.mode=mode;self.audit=audit;self.eligible=eligible;self.grams=OrderedDict();self.observer=None
    def prune(self):
        # Every retained factor always has both immutable certificates. No
        # detached bound alias or missing metadata silently used on cache hit.
        for k in tuple(self.bounds):
            if k not in self.entries:self.bounds.pop(k)
        for k in tuple(self.grams):
            if k not in self.entries:self.grams.pop(k)
        while len(self.entries)>MAX_BOUNDS:
            k,f=self.entries.popitem(last=False);self.bytes-=f.bytes();self.bounds.pop(k,None);self.grams.pop(k,None);self.stats['proof_count_evict']+=1
        require(set(self.entries)==set(self.bounds)==set(self.grams),'retained factor/Gram certificate bijection')
    def store(self,k,f,b,z):
        require(type(z)is Proof and z.valid(f,b),'exact retained Gram pin');size=f.bytes()
        if size<=self.factor_budget:
            while self.bytes+size>self.factor_budget:
                self.bytes-=self.entries.popitem(last=False)[1].bytes();self.stats['evictions']+=1
            try:self.entries[k]=f;self.bytes+=size;self.bounds[k]=b;self.grams[k]=z;self.bounds.move_to_end(k);self.grams.move_to_end(k);self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
            except ValueError:
                if self.manager.retired:raise
                self.stats['uncached_budget_refused']+=1
        self.prune()
    def replace(self,k,f,b,z):
        old=self.entries.pop(k,None)
        if old is not None:self.bytes-=old.bytes()
        self.bounds.pop(k,None);self.grams.pop(k,None);self.store(k,f,b,z)
    def choose(self,l):
        t=perf_counter_ns();best=None
        for k,f in self.entries.items():
            b=self.bounds.get(k);z=self.grams.get(k)
            if type(b)is not Bounds or type(z)is not Proof or type(f)is not Factor or f.layout.seed!=l.seed or f.layout.width!=l.width or abs(f.layout.r-l.r)>self.max_edit or 2*len(set(f.layout.keys)^set(l.keys))>self.max_edit:continue
            m=overlap(f.layout,l,self.max_edit)
            if m is None or not z.valid(f,b):continue
            score=(len(m[3])+len(m[4]),-len(m[2]),k)
            if best is None or score<best[0]:best=(score,f,b,z,m)
        self.stats['candidate_search_ns']+=perf_counter_ns()-t;self.stats['candidate_searches']+=1;return best
    def full_gram(self,l):
        t=perf_counter_ns();G=direct_gram(l)if len(l.keys)==1 else l.gram(self.pairs);self.stats['full_gram_ns']+=perf_counter_ns()-t;self.stats['full_gram_builds']+=1;return G
    def get(self,ss,w,seed):
        self.manager.guard();k=layout_key(ss,w,seed);f=self.entries.pop(k,None);b=self.bounds.get(k);z=self.grams.get(k)
        if f is not None:
            if type(z)is Proof and z.valid(f,b)and f.layout.signature==k:
                self.entries[k]=f;self.bounds.move_to_end(k);self.grams.move_to_end(k);self.stats['hits']+=1;return Forward(f.layout,self),CheckedInverse(f,b,z,self),f.condition
            self.bytes-=f.bytes();self.bounds.pop(k,None);self.grams.pop(k,None);self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);work=work_model(l);require(work<=self.work,'same integer work cap');self.stats['peak_work']=max(self.stats['peak_work'],work);t=perf_counter_ns();old=self.choose(l)if self.mode!='full'and len(l.keys)>1 and (self.mode!='adaptive_full'or any(w==l.width for w,_ in self.eligible))else None;G=None;kind='full';parent=b'';use_derive=False
        if old is not None:
            m=old[-1];phase='delete'if m[3]and not m[4]else'restore'if m[4]and not m[3]else'mixed';use_derive=self.mode.startswith('derived')or(self.mode=='adaptive_full'and (l.width,phase)in self.eligible)
            if self.mode=='adaptive_full'and not use_derive:self.stats['dev_skip']+=1
        if old is not None and use_derive:
            _,prev,pb,pz,m=old;rr=max(prev.layout.r,l.r);need=work+8*(6*rr*rr+8*rr*(len(m[3])+len(m[4])))+65536;self.stats['derive_attempts']+=1;self.stats['derive_work_peak']=max(self.stats['derive_work_peak'],need);td=perf_counter_ns()
            try:
                require(need<=self.work,'derived Gram transient cap');G,info=derive(prev,pb,pz,l,m,self.pairs)
                if self.audit:
                    ta=perf_counter_ns();independent=l.gram(PairCache(0));self.stats['independent_audit_ns']+=perf_counter_ns()-ta
                    if not np.array_equal(G,independent):self.stats['independent_mismatch']+=1;raise ValueError('independent current full Gram differential mismatch')
                    self.stats['independent_audits']+=1
                kind='derived';parent=pz.gram_sha;self.stats['derive_success']+=1
                for field,v in info.items():self.stats[field]+=v
            except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['derive_refused']+=1;G=None;kind='full';parent=b''
            self.stats['derive_ns']+=perf_counter_ns()-td
        if G is None:
            G=self.full_gram(l)
            if old is not None and use_derive:self.stats['derive_full_fallback']+=1
        f=b=None
        if old is not None and self.mode.endswith('incremental'):
            _,prev,pb,pz,m=old;rr=max(prev.layout.r,l.r);edit=len(m[3])+len(m[4]);need=work+8*(8*rr*rr+8*rr*edit)+65536;self.stats['incremental_attempts']+=1;self.stats['incremental_work_peak']=max(self.stats['incremental_work_peak'],need);tf=perf_counter_ns()
            try:
                require(need<=self.work,'incremental factor transient cap');f,b,info=incremental(prev,pb,l,G,m);self.stats['incremental_success']+=1
                for field in ('removed','added','swaps','condition_refresh','condition_refresh_ns'):self.stats['factor_'+field]+=info[field]
                self.stats['max_incremental_condition']=max(self.stats['max_incremental_condition'],info['condition']);self.stats['max_incremental_residual']=max(self.stats['max_incremental_residual'],info['residual'])
            except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['incremental_refused']+=1
            self.stats['incremental_ns']+=perf_counter_ns()-tf
        if f is None:
            tf=perf_counter_ns()
            try:f,b=full(l,G)
            except (ValueError,np.linalg.LinAlgError):self.stats['condition_refused']+=1;raise
            self.stats['full_builds']+=1;self.stats['full_ns']+=perf_counter_ns()-tf
            if old is not None and self.mode.endswith('incremental'):self.stats['full_factor_fallback']+=1
        td=perf_counter_ns();z=issue(f,b,G,kind,parent);self.stats['digest_issue_ns']+=perf_counter_ns()-td
        if kind=='derived':self.stats['derived_issued']+=1
        if kind=='derived'and self.observer is not None:
            ta=perf_counter_ns();self.observer(ss,l,z);self.stats['observer_ns']+=perf_counter_ns()-ta
        self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t;self.store(k,f,b,z);return Forward(l,self),CheckedInverse(f,b,z,self),f.condition
    def accounting(self):return super().accounting()|dict(mode=self.mode,audit=self.audit,eligible=self.eligible,gram_proof_entries=len(self.grams),gram_proof_heap=heap(self.grams))
class Pool(PriorPool):
    def __init__(self,gate,mode='derived_full',audit=False,max_edit=MAX_EDIT,eligible=()):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK,'same exact source geometry budget');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Cache(original.budget,original.pairs.budget,original.work,mode,audit,max_edit,eligible);p=GuardedPair(original.pairs.budget);c.pairs=p;c.manager=p.manager=self;c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=(c.bounds,c.grams);self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-p.budget-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
    def deep_audit(self):
        a=super().deep_audit();c=self.common
        if set(c.grams)!=set(c.entries)or any(type(z)is not Proof or not z.valid(c.entries[k],c.bounds[k])for k,z in c.grams.items()):self.retire('invalid Gram certificate pin');raise ValueError('invalid Gram certificate pin')
        return a
    def cold(self):super().cold();self.common.grams.clear()
