"""Explicit detached native integer Gram source reader, same W34/W35 guards."""
from collections import Counter
from ..hkb.contract import require
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_incremental_factor_jan01.read import Reader as PriorReader
from .cache import Pool,MAX_EDIT,TOTAL,WORK
class Reader(PriorReader):
    def __init__(self,gate,mode='native_full',eligible=(),max_edit=MAX_EDIT,strict_audit=False):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit actual native integer geometry');self.gate=gate;self.pool=Pool(gate,mode,eligible,max_edit,strict_audit);self.stats=Counter();self.pool.extra_meta=(self.pool.common.bounds,self.pool.common.grams,self.stats)
