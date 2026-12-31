"""M211 process-owned immutable packed observed sources.
Validate canonical source once on acquisition; private bytes and original
digest retain exact source-generation semantics. Same M207 mathematics,
no bypass of source-current receipt or external attestation.
"""
from dataclasses import dataclass
import numpy as np
from .protected_effect_growth import ProtectedEffectGrowth,GrowthSource,observe
from .active_demonstration_authority import valid
@dataclass(frozen=True)
class _OwnedSource:
    source:str
    source_pin:str
    count:int
    width:int
    key_bytes:bytes
    effect_bytes:bytes
    original_digest:str
    @property
    def raw_keys(self):return np.frombuffer(self.key_bytes,dtype='<f8').reshape(self.count,self.width)
    @property
    def effect(self):return np.frombuffer(self.effect_bytes,dtype='<f8')
    def digest(self):return self.original_digest

def _own(o,width):
    if type(o)is not GrowthSource or not valid(o,o.digest()) or observe(o.source,o.source_pin,o.raw_keys,o.effect,max_width=width)!=o:
        raise ValueError('bad external measured source')
    x=np.asarray(o.raw_keys,dtype='<f8');y=np.asarray(o.effect,dtype='<f8')
    return _OwnedSource(o.source,o.source_pin,len(x),width,x.tobytes(order='C'),y.tobytes(order='C'),o.digest())
class PreparedProtectedEffectGrowth(ProtectedEffectGrowth):
    """No externally mutable arrays enter the internal source inventory."""
    def __init__(self,base,encoder_pin,**kw):
        width=kw.get('max_width',3072);owned=tuple(_own(o,width) for o in base)
        super().__init__(owned,encoder_pin,**kw)
    def _validate_inventory(self,base,waves):
        rows=tuple(base)+tuple(o for w in waves for o in w)
        if len(rows)>4096 or any(type(o)is not _OwnedSource for o in rows) or len({o.source for o in rows})!=len(rows):raise ValueError('non-owned or duplicate source inventory')
        # Owned packets are immutable bytes, validated before publication.
        if any(o.width!=self.max_width or len(o.key_bytes)!=8*o.width*o.count or len(o.effect_bytes)!=24 for o in rows):raise ValueError('packed inventory shape')
    def append(self,wave,*,expected):
        with self._lock:
            if expected!=self.pin():raise ValueError('stale prepared owner')
            wave=tuple(wave)
            if not 1<=len(wave)<=64:raise ValueError('bounded source wave')
            return super().append(tuple(_own(o,self.max_width) for o in wave),expected=expected)
