"""Detached actual source geometry reader; same W34 source/heap contract."""
from collections import Counter
from ..hkb.contract import require
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_incremental_factor_jan01.read import Reader as PriorReader
from ..purple_krylov_residual_jan01.read import Reader as NativeReader,Policy as NativePolicy
from .cache import Pool,MAX_EDIT,TOTAL,WORK
class Reader(PriorReader):
    def __init__(self,gate,mode='derived_full',audit=False,max_edit=MAX_EDIT,eligible=()):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit actual shared lattice geometry');self.gate=gate;self.pool=Pool(gate,mode,audit,max_edit,eligible);self.stats=Counter();self.pool.extra_meta=(self.pool.common.bounds,self.pool.common.grams,self.stats)
class NativeControl(NativeReader):
    def __init__(self,gate):
        from collections import OrderedDict
        from ..purple_krylov_residual_jan01.solver import MAX_ITER
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40,'explicit native cold control');self.gate=gate;self.policy=NativePolicy(());self.mode='pcg';self.limit=MAX_ITER;self.fallback=True;self.kernel='native';self.stats=Counter();self.kstats=Counter();self.seen=OrderedDict();self.pool=Pool(gate,'full');self.pool.extra_meta=(self.pool.common.bounds,self.pool.common.grams,self.seen,self.stats,self.kstats,self.policy)
