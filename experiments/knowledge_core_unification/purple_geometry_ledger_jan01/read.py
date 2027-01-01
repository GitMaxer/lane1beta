"""Controlled capability for exact existing pooled numeric and source reads."""
from collections import Counter
from ..hkb.contract import require
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_adaptive_lu_jan01.read import Policy
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.read import PooledReader
from ..purple_pooled_geometry_jan01.pool import CheapDemand
from .ledger import LedgerPool
class LedgerReader(PooledReader):
    def __init__(self,gate,policy):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(policy)is Policy,'explicit controlled ledger geometry')
        self.gate=gate;self.policy=policy;self.rows=RowCache(0);self.demand=CheapDemand();self.stats=Counter();self.batch=0;self.pool=LedgerPool(gate,self.rows,self.demand,policy.rows);self.pool.extra_meta=self.stats
    def check_cache(self):
        if self.gate.cache is not self.pool.common:self.pool.retire('replaced geometry cache');raise ValueError('replaced detached geometry cache')
    def before_source(self):self.check_cache();self.pool.begin();self.stats['source_workspace_bound']=self.gate.cache.work+self.pool.total
    def after_source(self):self.pool.end(source=True)
    def read_batch(self,x,keys,force=None):
        if not x.current():return tuple(('stale_or_pending',None)for _ in keys)
        try:self.check_cache();self.pool.begin()
        except ValueError:return tuple(('interference',None)for _ in keys)
        try:
            out=super().read_batch(x,keys,force);self.pool.end();return out
        except ValueError:
            self.pool.opened=False;self.pool.finish_call();return tuple(('interference',None)for _ in keys)
        finally:self.pool.opened=False
    def requalify(self):self.pool.requalify()
    def controlled(self,fn):
        self.check_cache();self.pool.begin()
        try:return fn()
        finally:self.pool.end(source=True)
