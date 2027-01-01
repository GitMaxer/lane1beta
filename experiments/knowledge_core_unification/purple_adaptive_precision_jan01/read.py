"""Controlled actual source reader with scoped geometry-only policy."""
from collections import Counter
from ..hkb.contract import require
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_packed_factor_jan01.read import Reader as Prior
from .cache import Pool,Policy
class Reader(Prior):
    def __init__(self,gate,policy):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit actual tier lattice geometry');self.gate=gate;self.pool=Pool(gate,policy);self.stats=Counter();self.pool.extra_meta=self.stats
    def read_batch(self,x,keys):
        c=self.pool.common;c.begin_scope('read')
        try:return super().read_batch(x,keys)
        finally:c.end_scope()
    def before_source(self):
        self.pool.common.begin_scope('source')
        try:super().before_source()
        except Exception:self.pool.common.end_scope();raise
    def after_source(self):
        try:super().after_source()
        finally:self.pool.common.end_scope()
    def cold(self):super().cold();self.pool.common.reset_history()
