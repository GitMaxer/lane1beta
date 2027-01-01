"""Explicit detached native integer Walsh candidate, same source and M gate."""
from collections import Counter
from threading import get_ident
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_persistent_shared_jan01.gate import PersistentSharedGate
from ..purple_geometry_ledger_jan01.ledger import GuardedPair
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from ..purple_packed_factor_jan01.cache import Cache as PackedCache,Pool as PriorPool
from ..purple_packed_factor_jan01.read import Reader as PriorReader
from ..purple_adaptive_precision_jan01.cache import Cache as TierCache,Policy
from ..purple_adaptive_precision_jan01.read import Reader as TierReader
from .inverse import Checked
from .kernel import status
class StreamMixin:
    def get(self,ss,w,seed):
        f,c,b=super().get(ss,w,seed);return f,Checked(c.f,self),b
    def accounting(self):return super().accounting()|dict(stream_library=status())
class Static(StreamMixin,PackedCache):pass
class Tier(StreamMixin,TierCache):pass
class Pool(PriorPool):
    def __init__(self,gate,p):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK and original.pairs.budget==0,'same actual geometry cap zero pair reserve');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Tier(original.budget,0,original.work,p)if type(p)is Policy else Static(original.budget,0,original.work,p);q=GuardedPair(0);c.pairs=q;c.manager=q.manager=self;c.entries=self.make(c,'factor');q.entries=self.make(q,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=None;self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
class StaticReader(PriorReader):
    def __init__(self,gate,p):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and p in(32,64),'explicit actual static native candidate');self.gate=gate;self.pool=Pool(gate,p);self.stats=Counter();self.pool.extra_meta=self.stats
class AdaptiveReader(TierReader):
    def __init__(self,gate,p):
        require(type(gate)is PersistentSharedGate and gate.policy.carrier=='geo'and gate.policy.lattice_bits==40 and type(p)is Policy,'explicit actual tier native candidate');self.gate=gate;self.pool=Pool(gate,p);self.stats=Counter();self.pool.extra_meta=self.stats
