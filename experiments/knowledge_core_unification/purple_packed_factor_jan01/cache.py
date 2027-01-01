"""Typed packed geometry cache, same actual ledger cap and factor/pair reserve.
Native exact Gram, original full rank proof, quantized lower candidate only.
"""
from collections import Counter
from threading import get_ident
from time import perf_counter_ns
from hashlib import sha256
from sys import getsizeof
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import IntegerCache,Layout,Forward,work_model
from ..purple_shared_basis_jan01.codec import layout_key
from ..purple_compact_walsh_jan01.walsh import digest as pair_digest
from ..purple_incremental_factor_jan01.factor import full
from ..purple_derived_gram_jan01.gram import direct_gram
from ..purple_native_gram_jan01.kernel import full_native,status as gram_status
from ..purple_geometry_ledger_jan01.ledger import GuardedInteger,GuardedPair,LedgerPool,LedgerLRU
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .factor import Packed,pack,status
from .inverse import Checked
class PackedLru(LedgerLRU):
    def _value(self,k,v):
        if self.name!='factor':return super()._value(k,v)
        require(type(k)is str and type(v)is Packed and v.intact()and v.layout.signature==k,'typed immutable packed geometry entry');return heap(k)+heap(v)+getsizeof((k,v))+96
class Cache(GuardedInteger):
    def __init__(self,budget,pair_budget,work,precision=32):
        super().__init__(budget,pair_budget,work);require(precision in(32,64)and pair_budget in(0,96<<10),'factorial explicit packed precision/reserve');self.precision=precision;self.enabled=True;self.observer=None
    def full_current(self,l):
        t=perf_counter_ns();work=work_model(l);require(work<=self.work,'same exact native Gram work');self.stats['peak_work']=max(self.stats['peak_work'],work)
        if len(l.keys)==1:G=direct_gram(l);self.stats['analytic_full_gram']+=1
        else:
            try:G,info=full_native(l);self.stats['native_gram_success']+=1;self.stats['native_gram_work_peak']=max(self.stats['native_gram_work_peak'],info['native_work'])
            except (ValueError,TypeError,AttributeError,OSError,OverflowError):G=l.gram(self.pairs);self.stats['python_gram_fallback']+=1
        self.stats['gram_ns']+=perf_counter_ns()-t;tf=perf_counter_ns()
        try:f,b=full(l,G)
        except (ValueError,np.linalg.LinAlgError):self.stats['condition_refused']+=1;raise
        self.stats['full_factor_ns']+=perf_counter_ns()-tf;self.stats['full_builds']+=1;return f,b,G
    def pack_current(self,f,b,G,precision):
        t=perf_counter_ns();l=f.layout;need=work_model(l)+8*4*l.r*l.r+65536;require(need<=self.work,'packed factor known quantization work');self.stats['pack_work_peak']=max(self.stats['pack_work_peak'],need)
        try:z=pack(f,b,G,precision)
        except (ValueError,TypeError,np.linalg.LinAlgError,OverflowError):
            if precision==64:raise
            self.stats['fp32_pack_refused']+=1;z=pack(f,b,G,64)
        self.stats['pack_ns']+=perf_counter_ns()-t;self.stats['packed'+str(z.precision)+'_builds']+=1;self.stats['max_quant_res']=max(self.stats['max_quant_res'],z.quant_res);return z
    def store(self,k,z):
        require(type(z)is Packed and z.intact()and z.layout.signature==k,'exact packed geometry cache pin');size=z.bytes()
        if size<=self.factor_budget:
            while self.bytes+size>self.factor_budget:self.bytes-=self.entries.popitem(last=False)[1].bytes();self.stats['evictions']+=1
            try:self.entries[k]=z;self.bytes+=size;self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
            except ValueError:
                if self.manager.retired:raise
                self.stats['uncached_budget_refused']+=1
        else:self.stats['uncached_size']+=1
    def replace_fp64(self,k,f,b,G):
        old=self.entries.pop(k,None)
        if old is not None:self.bytes-=old.bytes()
        z=self.pack_current(f,b,G,64);self.store(k,z);self.stats['fp64_replacements']+=1
        if self.observer is not None:self.observer(z,'fallback')
    def get(self,ss,w,seed):
        self.manager.guard();k=layout_key(ss,w,seed);z=self.entries.pop(k,None)
        if z is not None:
            if type(z)is Packed and z.intact()and z.layout.signature==k:self.entries[k]=z;self.stats['hits']+=1;self.stats['fp'+str(z.precision)+'_hits']+=1;return Forward(z.layout,self),Checked(z,self),z.condition
            self.bytes-=z.bytes();self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);t=perf_counter_ns();f,b,G=self.full_current(l);z=self.pack_current(f,b,G,self.precision);self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t
        if self.observer is not None:self.observer(z,'build')
        self.store(k,z);return Forward(l,self),Checked(z,self),z.condition
    def accounting(self):return super().accounting()|dict(precision_requested=self.precision,precision_retained=dict(Counter(z.precision for z in self.entries.values())),lower_payload=sum(len(z.lower)for z in self.entries.values()),packed_library=status(),gram_library=gram_status())
class Pool(LedgerPool):
    def __init__(self,gate,precision=32):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK and original.pairs.budget in(0,96<<10),'same actual geometry cap/factorial pair reserve');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Cache(original.budget,original.pairs.budget,original.work,precision);p=GuardedPair(original.pairs.budget);c.pairs=p;c.manager=p.manager=self;c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=None;self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-p.budget-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
    def make(self,owner,name):
        m=PackedLru(owner,name,self);self.maps.append(m);return m
    def deep_audit(self):
        self.guard();require(self.common.budget==self.total and self.common.work==self.work,'same geometry policy');
        for m in self.maps:
            if set(m)!=set(m.charges)or m.payload!=sum(m.charges.values())or any(m.charges[k]<m._value(k,v)for k,v in m.items()):self.retire('packed LRU undercount');raise ValueError('packed LRU undercount')
            if m.name=='factor'and any(type(v)is not Packed or v.layout.signature!=k or not v.intact()for k,v in m.items()):self.retire('invalid packed pin');raise ValueError('invalid packed pin')
            if m.name=='pair'and any(v[2]!=pair_digest([k.hex(),v[0],sha256(v[1]).hexdigest()])for k,v in m.items()):self.retire('invalid pair pin');raise ValueError('invalid pair pin')
        a=self.actual();ch=self.charged();self.last_actual=a;self.stats['audits']+=1;self.stats['actual_peak']=max(self.stats['actual_peak'],a)
        if a>ch or ch>self.total:self.retire('independent heap undercount');raise ValueError('geometry ledger audit refused')
        return a
