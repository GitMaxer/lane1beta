"""State-indexed receptor transport using only expected pre-event receptivity.
Learned coordinates are mapped to currently ranked physical cells, not
labels. Same residual norm, native tangent projection, angle and gates.
"""
from contextlib import contextmanager
import numpy as np
from receptor import receiver_pack
from dataclasses import dataclass

def physical_to_rank(weights,policy='rank',seed=0):
    w=np.asarray(weights,float)
    if w.ndim!=1 or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('receptive ABI')
    if policy=='static':return np.arange(len(w))
    if policy=='shuffled_rank':w=w[np.random.default_rng(seed).permutation(len(w))]
    elif policy!='rank':raise ValueError('policy')
    order=np.argsort(-w,kind='stable')
    inv=np.empty(len(w),np.int64);inv[order]=np.arange(len(w))
    return inv

@dataclass(frozen=True)
class TransportMap:
    map:object
    policy:str='static'
    seed:int=0
    @property
    def n(self):return self.map.n
    @property
    def rank(self):return self.map.rank
    def respond(self,f):return self.map.respond(f)

@dataclass(frozen=True)
class Mapped:
    map:object
    permutation:np.ndarray
    @property
    def n(self):return self.map.n
    @property
    def rank(self):return self.map.rank
    def respond(self,f):return self.map.respond(f)[self.permutation]

def transport_pack(g,alpha,branch,ff,contacts,weights,maps):
    mm={k:Mapped(m,physical_to_rank(weights,getattr(m,'policy','static'),getattr(m,'seed',0))) for k,m in maps.items()}
    return receiver_pack(g,alpha,branch,ff,contacts,weights,mm)

@contextmanager
def scoped_transport():
    import receiver_adapter
    old=receiver_adapter.receiver_pack;receiver_adapter.receiver_pack=transport_pack
    try:yield
    finally:receiver_adapter.receiver_pack=old
