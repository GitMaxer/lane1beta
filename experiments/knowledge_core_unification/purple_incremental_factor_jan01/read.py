"""Detached actual source controlled cache reader; no authority replacement."""
from collections import Counter
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_shared_basis_jan01.gate import Issued
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_pooled_geometry_jan01.read import cheap_meta,work_geometry,nongeometry_bound
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .cache import Pool,MAX_EDIT,TOTAL,WORK
class Reader:
    def __init__(self,gate,enabled=True,max_edit=MAX_EDIT):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit actual shared lattice geometry');self.gate=gate;self.pool=Pool(gate,enabled,max_edit);self.stats=Counter();self.pool.extra_meta=(self.pool.common.bounds,self.stats)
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
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct query')
        if type(x)is not Issued or x.gate is not self.gate or not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:self.check_cache();self.pool.begin()
        except ValueError:return tuple(('interference',None)for _ in keys)
        try:
            t=perf_counter_ns();inv=validate_issue(x,already_current=True);iv=heap(inv);del inv;self.stats['auth_ns']+=perf_counter_ns()-t;groups={}
            for k in keys:
                if k in x.memory._index:groups.setdefault(x.memory._index[k],[]).append(k)
            non=nongeometry_bound(keys,groups,iv);worst=0
            for pid,ks in groups.items():
                p=x.pages[pid];m=cheap_meta(p,x.memory.policy,tuple(dict.fromkeys(ks)));geo=work_geometry(m,'full');rr=min(m.width,m.r+MAX_EDIT);geo+=8*(8*rr*rr+8*rr*MAX_EDIT)+65536 if self.pool.common.enabled else 0;worst=max(worst,geo)
            self.pool.charge_work(worst,non);t=perf_counter_ns();out=x.read_batch(keys);self.stats['read_ns']+=perf_counter_ns()-t;self.stats['batches']+=1;self.pool.end();return out
        except (ValueError,TypeError,AttributeError,KeyError):self.stats['refused']+=1;return tuple(('interference',None)for _ in keys)
        finally:self.pool.opened=False;self.pool.finish_call()
    def accounting(self):return dict(self.stats,pool=self.pool.accounting())
