"""Conservative incremental charge for immutable geometry LRU entries.
Controlled detached capability; no content/source/cache of answer values.
"""
from collections import OrderedDict,Counter
from sys import getsizeof
from threading import get_ident
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_integer_residual_jan01.decoder import IntegerCache,Factor
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_adaptive_lu_jan01.lu import Row
from ..purple_pooled_geometry_jan01.pool import Pool,TOTAL,WORK,META,DEMAND,CheapDemand
META_CHARGE=32<<10
class LedgerLRU(OrderedDict):
    def __init__(self,owner,name,manager):
        super().__init__();self.owner=owner;self.name=name;self.manager=manager;self.charges={};self.payload=0;self.last=None
    def metadata(self):return (self.charges,self.last,self.payload,self.name)
    def charge(self):return self.payload+getsizeof(self)+getsizeof(self.charges)+512
    def _value(self,k,v):
        if self.name=='factor':require(type(v)is Factor and type(k)is str,'immutable factor entry')
        elif self.name=='row':require(type(v)is Row and type(k)is tuple,'immutable row entry')
        elif self.name=='pair':require(type(k)is bytes and type(v)is tuple and len(v)==4 and type(v[1])is bytes and type(v[2])is bytes,'immutable spectrum')
        else:require(type(k)is bytes and type(v)is tuple and len(v)==2 and all(type(i)is int for i in v),'immutable demand')
        # Conservative sum of unique objects within one entry. Cross-entry
        # shared keys/strings are deliberately double-charged. +96 charges
        # ledger integer/key bookkeeping (container capacities separately).
        return heap(k)+heap(v)+getsizeof((k,v))+96
    def __setitem__(self,k,v):
        self.manager.guard();require(k not in self,'no untracked replacement')
        if self.last is not None and self.last[0]==k and self.last[1]==id(v) and self.name in ('factor','row') and self.last[3]==v.pin:
            cost=self.last[2];self.manager.stats['charge_reuse']+=1
        else:cost=self._value(k,v);self.manager.stats['entry_measure']+=1
        self.last=None
        # Predict container growth conservatively. This is intentionally a
        # reserve, not a claim about a particular CPython resize threshold.
        self.manager.reserve(self,cost,2*(getsizeof(self)+getsizeof(self.charges))+2048)
        super().__setitem__(k,v);self.charges[k]=cost;self.payload+=cost
        # Exact boundary assertion; fail closed if allocator capacity growth
        # violates conservative reserve. Undo before external read proceeds.
        if self.manager.charged()>self.manager.total:
            super().pop(k);self.charges.pop(k);self.payload-=cost;self.manager.retire('post_insert');raise ValueError('geometry charge cap')
        self.manager.stats['charged_peak']=max(self.manager.stats['charged_peak'],self.manager.charged())
    def _removed(self,k,v):
        cost=self.charges.pop(k);self.payload-=cost;self.last=(k,id(v),cost,getattr(v,'pin',None));self.manager.stats['removals']+=1
    def pop(self,k,*fallback):
        self.manager.guard()
        if k not in self:return super().pop(k,*fallback)
        v=super().pop(k);self._removed(k,v);return v
    def popitem(self,last=True):
        self.manager.guard();k,v=super().popitem(last=last);self._removed(k,v);return k,v
    def clear(self):
        self.manager.guard();super().clear();self.charges.clear();self.payload=0;self.last=None
    def __delitem__(self,k):self.pop(k)
    def move_to_end(self,k,last=True):self.manager.guard();return super().move_to_end(k,last=last)
    def update(self,*a,**k):raise ValueError('uncontrolled LRU update')
    def setdefault(self,*a,**k):raise ValueError('uncontrolled LRU setdefault')
    def __ior__(self,*a):raise ValueError('uncontrolled LRU union')
class GuardedPair(PairCache):
    def get(self,*a):self.manager.guard();return super().get(*a)
class GuardedInteger(IntegerCache):
    def get(self,*a):self.manager.guard();return super().get(*a)
class LedgerPool(Pool):
    def __init__(self,gate,rows,demand,policy):
        # Ordinary bootstrap cache is explicitly discarded, not duplicated.
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK,'detached geometry attachment')
        self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=rows;self.demand=demand
        c=GuardedInteger(original.budget,original.pairs.budget,original.work);p=GuardedPair(original.pairs.budget);c.pairs=p;c.manager=p.manager=self
        c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');rows.rows=self.make(rows,'row');demand.rows=self.make(demand,'demand');gate.cache=c
        self.common=c;self.policy=policy;self.work=WORK;self.extra_meta=None;self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-p.budget-META-DEMAND-(128<<10);rows.budget=self.row_max
        self.balance();self.deep_audit();self.opened=False
    def make(self,owner,name):
        x=LedgerLRU(owner,name,self);self.maps.append(x);return x
    def retire(self,reason):self.retired=True;self.reason=reason;self.stats['retirements']+=1
    def guard(self):
        if not self.opened or self.retired or self.thread!=get_ident() or not self.bound_maps():
            self.retire('uncontrolled geometry access');raise ValueError('detached geometry capability closed')
    def bound_maps(self):
        return self.common.entries is self.maps[0] and self.common.pairs is self.maps[1].owner and self.common.pairs.entries is self.maps[1] and self.rows.rows is self.maps[2] and self.demand.rows is self.maps[3]
    def charged(self):return META_CHARGE+sum(m.charge()for m in self.maps)
    def reserve(self,dest,cost,growth):
        while self.charged()+cost+growth>self.total:
            # Avoid evicting current selected set first; preserve requested
            # insertion priority but never a hidden additional capacity.
            order=(self.maps[1],self.maps[0],self.maps[2],self.maps[3])if dest.name=='row'else(self.maps[2],self.maps[1],self.maps[0],self.maps[3])
            victim=next((m for m in order if m and m is not dest),None)or(dest if dest else None)
            if victim is None: self.stats['entry_refused']+=1;raise ValueError('immutable entry cannot fit accounted geometry')
            _,v=victim.popitem(last=False)
            if victim.name=='factor':victim.owner.bytes-=v.bytes()
            elif victim.name=='pair':victim.owner.bytes-=v[-1]
            elif victim.name=='row':victim.owner.bytes-=v.size()
            self.stats['ledger_cross_evict']+=1
            # Shrink retained dict capacities on empty LRU.
            if not victim:victim.clear()
    def actual(self):
        # Independent whole graph walk. Ledger LRU attributes explicitly
        # included because mapping traversal otherwise skips __dict__.
        return heap((self,tuple(vars(m)for m in self.maps)))
    def deep_audit(self):
        self.guard();require(self.common.budget==self.total and self.common.work==self.work,'visible geometry policy unchanged')
        for m in self.maps:
            if set(m)!=set(m.charges)or m.payload!=sum(m.charges.values()) or any(m.charges[k]!=m._value(k,v)for k,v in m.items()):self.retire('LRU ledger divergence');raise ValueError('LRU ledger divergence')
        a=self.actual();ch=self.charged();self.last_actual=a;self.stats['audits']+=1;self.stats['actual_peak']=max(self.stats['actual_peak'],a)
        if a>ch or ch>self.total:self.retire('independent heap undercount');raise ValueError('geometry ledger audit refused')
        return a
    def audit(self,priority='full'):
        self.guard();require(self.charged()<=self.total,'ledger cap');self.stats['incremental_checks']+=1
    def audit_if_changed(self,before,priority):
        self.guard();require(self.charged()<=self.total,'ledger cap');self.stats['incremental_checks']+=1
    def begin(self):
        if self.retired:raise ValueError('explicit geometry requalification required')
        require(not self.opened,'exclusive geometry capability');self.opened=True;self.thread=get_ident();self.calls+=1
        if self.calls%32==0:
            try:self.deep_audit()
            except Exception:self.opened=False;raise
    def end(self,source=False):
        try:
            self.guard();require(self.charged()<=self.total,'ledger cap')
            if source:self.deep_audit()
        finally:self.opened=False;self.finish_call()
    def requalify(self):
        # No silent resurrection: independent audit of unchanged retained
        # cache. Corrupted/missing charge map cannot requalify; explicit
        # detached reattachment is required in that case.
        require(not self.opened and self.retired,'closed retired capability');self.retired=False;self.opened=True;self.thread=get_ident()
        try:self.deep_audit();self.reason='';self.stats['requalified']+=1
        except Exception:self.retire('failed requalification');raise
        finally:self.opened=False
    def cold(self):
        self.begin()
        try:super().cold()
        finally:self.end()
    def accounting(self):
        # Out-of-timing independent measured heap, no new authority.
        a=self.actual();require(a<=self.charged()<=self.total,'independent geometry cap');self.stats['actual_peak']=max(self.stats['actual_peak'],a)
        return dict(self.stats,total=self.total,work=self.work,modeled=self.modeled(),actual_aux_heap=a,charged=self.charged(),row_max=self.row_max,meta_charge=META_CHARGE,retired=self.retired,common=self.common.accounting(),rows=self.rows.accounting(),demand=dict(self.demand.stats,bytes=self.demand.size(),entries=len(self.demand.rows)))
