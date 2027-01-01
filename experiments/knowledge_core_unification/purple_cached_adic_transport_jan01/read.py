"""One fixed total geometry cache split between exact factor and modular basis.
Actual source authority unchanged; each successful read uses source proof and
authenticated exact spectrum, not cache contents as fact authority.
"""
from collections import Counter,defaultdict
from threading import get_ident
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_pooled_geometry_jan01.read import cheap_meta,work_geometry,nongeometry_bound
from ..purple_stream_walsh_jan01.read import Pool as OriginalPool,Static,TOTAL,WORK
from ..purple_pooled_geometry_jan01.pool import CheapDemand,META,DEMAND
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_geometry_ledger_jan01.ledger import GuardedPair
from ..purple_integer_residual_jan01.decoder import IntegerCache
from .gate import TransportGate,TransportIssued,inventory
from . import basis
class Pool(OriginalPool):
    def __init__(self,gate,p,remaining):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==remaining and original.work==WORK and original.pairs.budget==0 and 192<<10<=remaining<=TOTAL,'fixed modular+factor pool split')
        self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=remaining;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Static(original.budget,0,original.work,p);q=GuardedPair(0);c.pairs=q;c.manager=q.manager=self;c.entries=self.make(c,'factor');q.entries=self.make(q,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=None;self.active_work=0;self.dreserve=DEMAND;self.row_max=remaining-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
class Reader:
    def __init__(self,gate,p=32):
        require(type(gate)is TransportGate and gate.policy.carrier=='geo'and p in(32,64),'fixed modular reader')
        self.gate=gate;self.mod=gate.basis;self.reserve=gate._basis_cap;self.pool=Pool(gate,p,TOTAL-self.reserve);self.stats=Counter();self.pool.extra_meta=self.stats
    def check_cache(self):
        if self.gate.cache is not self.pool.common or self.gate.basis is not self.mod or self.gate._basis_cap!=self.reserve or self.pool.total+self.reserve!=TOTAL:self.pool.retire('replaced cache');raise ValueError('replaced/expanded cache')
    def cold(self):
        self.check_cache();self.pool.cold()
        if self.mod:self.mod.cold()
    def before_source(self):self.check_cache();self.pool.begin()
    def after_source(self):self.pool.end(source=True)
    def controlled(self,fn):
        self.before_source()
        try:return fn()
        finally:self.after_source()
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct modular transport read')
        if type(x)is not TransportIssued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:
            self.check_cache();self.pool.begin()
            if self.mod:self.mod.begin()
        except ValueError:
            self.pool.opened=False
            if self.mod:self.mod.opened=False
            return tuple(('interference',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=inventory(x.memory,x.root,x.count,self.gate._page_pins);iv=heap(inv);del inv;groups=defaultdict(list)
            for i,k in enumerate(keys):
                if k in x.memory._index:groups[x.memory._index[k]].append(k)
            self.stats['auth_ns']+=perf_counter_ns()-t;non=nongeometry_bound(keys,groups,iv);worst=0
            for pid,ks in groups.items():
                p=x.pages[pid];m=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(ks)));geo=work_geometry(m,'full');rr=min(m.width,m.r+16);geo+=8*(8*rr*rr+8*rr*16)+65536;extra=65536+max(1,p.width,2*sum(s.mask.bit_count()for s in p.slots))*1024+4*(p.original_bytes+len(p.packet))
                if p.kind=='adic8':extra+=basis.work_bound(p.envelope().layout(x.memory.policy),8)
                worst=max(worst,geo+extra)
            self.pool.charge_work(worst,non);t=perf_counter_ns();out=x.read_batch(keys);self.stats['read_ns']+=perf_counter_ns()-t;self.stats['batches']+=1
            if self.mod:self.mod.end()
            self.pool.end();return out
        except (ValueError,TypeError,AttributeError,KeyError):
            self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
        finally:
            self.pool.opened=False;self.pool.finish_call()
            if self.mod:self.mod.opened=False
    def accounting(self):
        a=self.pool.accounting();b=self.mod.accounting()if self.mod else {};actual=a['actual_aux_heap']+b.get('actual_aux_heap',0);charged=a['charged']+b.get('charged',0);require(actual<=charged<=TOTAL,'same total factored+modular auxiliary cap')
        return dict(self.stats,pool=a,modular=b,combined_aux_actual=actual,combined_aux_charged=charged,total=TOTAL)
