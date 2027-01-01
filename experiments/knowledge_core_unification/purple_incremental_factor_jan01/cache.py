"""Geometry-only incremental cache compatible with actual existing source gate.
Same Factor bytes, exact integer Forward/Inverse; candidate update never source
or proof authority. Strict controlled W31 actual auxiliary ledger and cap.
"""
from collections import Counter,OrderedDict
from threading import get_ident
from time import perf_counter_ns
from hashlib import sha256
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import IntegerCache,Layout,Factor,Forward,Inverse,work_model
from ..purple_compact_walsh_jan01.walsh import digest as pair_digest
from ..purple_shared_basis_jan01.codec import layout_key
from ..purple_geometry_ledger_jan01.ledger import GuardedInteger,GuardedPair,LedgerPool
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .factor import Bounds,full,overlap,incremental
MAX_BOUNDS=16;MAX_EDIT=16
class CheckedInverse:
    def __init__(self,f,b,cache):self.f=f;self.b=b;self.cache=cache
    def __matmul__(self,raw):
        try:return Inverse(self.f,self.cache)@raw
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            if self.b is None or self.b.kind!='incremental':raise
            # Numeric exact verification failed: same current geometry full
            # rebuild, no raw source fallback or relaxation of lattice proof.
            self.cache.manager.guard();self.cache.stats['proof_fallback']+=1;t=perf_counter_ns();l=self.f.layout;need=2*work_model(l);require(need<=self.cache.work,'proof fallback combined work cap');self.cache.stats['proof_fallback_work_peak']=max(self.cache.stats['proof_fallback_work_peak'],need);G=None if len(l.keys)==1 else l.gram(self.cache.pairs);f,b=full(l,G);self.cache.replace(l.signature,f,b);self.cache.stats['proof_fallback_ns']+=perf_counter_ns()-t;return Inverse(f,self.cache)@raw
class Cache(GuardedInteger):
    def __init__(self,budget,pair_budget,work,enabled=True,max_edit=MAX_EDIT):
        super().__init__(budget,pair_budget,work);require(type(enabled)is bool and type(max_edit)is int and 1<=max_edit<=MAX_EDIT,'bounded incremental policy');self.enabled=enabled;self.max_edit=max_edit;self.bounds=OrderedDict()
    def prune(self):
        for k in tuple(self.bounds):
            if k not in self.entries:self.bounds.pop(k)
        while len(self.bounds)>MAX_BOUNDS:self.bounds.popitem(last=False)
    def store(self,k,f,b):
        size=f.bytes()
        if size<=self.factor_budget:
            while self.bytes+size>self.factor_budget:
                self.bytes-=self.entries.popitem(last=False)[1].bytes();self.stats['evictions']+=1
            try:self.entries[k]=f;self.bytes+=size;self.bounds[k]=b;self.bounds.move_to_end(k);self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
            except ValueError:
                # Conservative per-entry reserve may decline retention, but
                # unretained candidate is still within modeled call work.
                if self.manager.retired:raise
                self.stats['uncached_budget_refused']+=1
        self.prune()
    def replace(self,k,f,b):
        old=self.entries.pop(k,None)
        if old is not None:self.bytes-=old.bytes()
        self.bounds.pop(k,None);self.store(k,f,b)
    def choose(self,l):
        t=perf_counter_ns();best=None
        for k,f in self.entries.items():
            b=self.bounds.get(k)
            if type(b)is not Bounds or type(f)is not Factor or f.layout.seed!=l.seed or f.layout.width!=l.width or abs(f.layout.r-l.r)>self.max_edit or 2*len(set(f.layout.keys)^set(l.keys))>self.max_edit:continue
            m=overlap(f.layout,l,self.max_edit)
            if m is None or not b.valid(f):continue
            score=(len(m[3])+len(m[4]),-len(m[2]),k)
            if best is None or score<best[0]:best=(score,f,b,m)
        self.stats['candidate_search_ns']+=perf_counter_ns()-t;self.stats['candidate_searches']+=1;return best
    def get(self,ss,w,seed):
        self.manager.guard();k=layout_key(ss,w,seed);f=self.entries.pop(k,None);b=self.bounds.get(k)
        if f is not None:
            if type(f)is Factor and f.layout.signature==k and f.intact():
                self.entries[k]=f;self.stats['hits']+=1
                if type(b)is Bounds and b.valid(f):self.bounds.move_to_end(k)
                else:b=None;self.bounds.pop(k,None)
                return Forward(f.layout,self),CheckedInverse(f,b,self),f.condition
            self.bytes-=f.bytes();self.bounds.pop(k,None);self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);work=work_model(l);require(work<=self.work,'integer workspace cap');self.stats['peak_work']=max(self.stats['peak_work'],work);t=perf_counter_ns();old=self.choose(l)if self.enabled and len(l.keys)>1 else None
        # Same exact Gram as stock; all cross-block and residual verification
        # use current deterministic geometry, never prior/source raw values.
        G=None if len(l.keys)==1 else l.gram(self.pairs);self.stats['gram_ns']+=perf_counter_ns()-t;tf=perf_counter_ns();f=b=None
        if old is not None:
            _,prev,pb,m=old;rr=max(prev.layout.r,l.r);edit=len(m[3])+len(m[4]);need=work+8*(8*rr*rr+8*rr*edit)+65536
            self.stats['incremental_attempts']+=1;self.stats['incremental_work_peak']=max(self.stats['incremental_work_peak'],need)
            try:
                require(need<=self.work,'incremental transient bound');f,b,info=incremental(prev,pb,l,G,m);self.stats['incremental_success']+=1
                for field in ('removed','added','swaps','condition_refresh','condition_refresh_ns'):self.stats[field]+=info[field]
                self.stats['max_incremental_condition']=max(self.stats['max_incremental_condition'],info['condition']);self.stats['max_incremental_residual']=max(self.stats['max_incremental_residual'],info['residual'])
            except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):self.stats['incremental_refused']+=1
            self.stats['incremental_ns']+=perf_counter_ns()-tf
        if f is None:
            tfull=perf_counter_ns()
            try:f,b=full(l,G)
            except (ValueError,np.linalg.LinAlgError):self.stats['condition_refused']+=1;raise
            self.stats['full_builds']+=1;self.stats['full_ns']+=perf_counter_ns()-tfull
            if old is not None:self.stats['full_fallback']+=1
        self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t;self.store(k,f,b);return Forward(l,self),CheckedInverse(f,b,self),f.condition
    def accounting(self):return super().accounting()|dict(bounds_entries=len(self.bounds),bounds_heap=heap(self.bounds),enabled=self.enabled,max_edit=self.max_edit)
class Pool(LedgerPool):
    def __init__(self,gate,enabled=True,max_edit=MAX_EDIT):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK,'same exact source geometry budget');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand()
        c=Cache(original.budget,original.pairs.budget,original.work,enabled,max_edit);p=GuardedPair(original.pairs.budget);c.pairs=p;c.manager=p.manager=self;c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=c.bounds;self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-p.budget-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
    def deep_audit(self):
        # CPython split-key instance dict capacities can shrink after more
        # immutable Factor/Layout objects are instantiated. Existing W31
        # strict equality wrongly retires on this harmless overcharge. Keep
        # prior conservative charge; independently reject any undercharge,
        # membership/sum divergence, invalid factor/pair pin, or bound pin.
        self.guard();require(self.common.budget==self.total and self.common.work==self.work,'same geometry policy');self.common.prune()
        for m in self.maps:
            if set(m)!=set(m.charges)or m.payload!=sum(m.charges.values()) or any(m.charges[k]<m._value(k,v)for k,v in m.items()):self.retire('LRU ledger undercount');raise ValueError('LRU ledger undercount')
            if m.name=='factor'and any(type(v)is not Factor or v.layout.signature!=k or not v.intact()for k,v in m.items()):self.retire('invalid factor pin');raise ValueError('invalid factor pin')
            if m.name=='pair'and any(v[2]!=pair_digest([k.hex(),v[0],sha256(v[1]).hexdigest()])for k,v in m.items()):self.retire('invalid pair pin');raise ValueError('invalid pair pin')
        for k,b in self.common.bounds.items():
            if type(b)is not Bounds or not b.valid(self.common.entries[k]):self.retire('invalid bound pin');raise ValueError('invalid bound pin')
        a=self.actual();ch=self.charged();self.last_actual=a;self.stats['audits']+=1;self.stats['actual_peak']=max(self.stats['actual_peak'],a)
        if a>ch or ch>self.total:self.retire('independent heap undercount');raise ValueError('geometry ledger audit refused')
        return a
    def cold(self):
        super().cold();self.common.bounds.clear()
