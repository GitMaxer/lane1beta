"""Same exact actual geometry ledger, fixed TransportGate capability."""
from collections import Counter,defaultdict
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_pooled_geometry_jan01.read import cheap_meta,work_geometry,nongeometry_bound
from ..purple_stream_walsh_jan01.read import Pool,TOTAL,WORK
from .gate import TransportGate,TransportIssued,inventory
class Reader:
    def __init__(self,gate,p=32):
        require(type(gate)is TransportGate and gate.policy.carrier=='geo'and p in(32,64),'fixed transport exact geometry');self.gate=gate;self.pool=Pool(gate,p);self.stats=Counter();self.pool.extra_meta=self.stats
    def check_cache(self):
        if self.gate.cache is not self.pool.common:self.pool.retire('replaced cache');raise ValueError('replaced cache')
    def cold(self):self.check_cache();self.pool.cold()
    def before_source(self):self.check_cache();self.pool.begin()
    def after_source(self):self.pool.end(source=True)
    def controlled(self,fn):
        self.before_source()
        try:return fn()
        finally:self.after_source()
    def read_batch(self,x,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct transport read')
        if type(x)is not TransportIssued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:self.check_cache();self.pool.begin()
        except ValueError:return tuple(('interference',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=inventory(x.memory,x.root,x.count,self.gate._page_pins);iv=heap(inv);del inv;groups=defaultdict(list)
            for i,k in enumerate(keys):
                if k in x.memory._index:groups[x.memory._index[k]].append(k)
            self.stats['auth_ns']+=perf_counter_ns()-t;non=nongeometry_bound(keys,groups,iv);worst=0
            for pid,ks in groups.items():
                p=x.pages[pid];m=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(ks)));geo=work_geometry(m,'full');rr=min(m.width,m.r+16);geo+=8*(8*rr*rr+8*rr*16)+65536;extra=65536+max(1,p.width,2*sum(s.mask.bit_count()for s in p.slots))*1024+4*(p.original_bytes+len(p.packet));worst=max(worst,geo+extra)
            self.pool.charge_work(worst,non);t=perf_counter_ns();out=x.read_batch(keys);self.stats['read_ns']+=perf_counter_ns()-t;self.stats['batches']+=1;self.pool.end();return out
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
        finally:self.pool.opened=False;self.pool.finish_call()
    def accounting(self):return dict(self.stats,pool=self.pool.accounting())
