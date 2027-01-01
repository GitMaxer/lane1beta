"""Actual source controlled packed factor cache, same exact read/source gate."""
from collections import Counter
from ..hkb.contract import require
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_incremental_factor_jan01.read import Reader as PriorReader
from .cache import Pool,TOTAL,WORK
class Reader(PriorReader):
    def __init__(self,gate,precision=32):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit actual packed lattice geometry');self.gate=gate;self.pool=Pool(gate,precision);self.stats=Counter();self.pool.extra_meta=self.stats
