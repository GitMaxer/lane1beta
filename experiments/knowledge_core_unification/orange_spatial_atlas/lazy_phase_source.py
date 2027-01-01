"""A29 canonical address snapshot with exact on-demand nested phase rows.

Source bytes stay canonical (8×5 uint8 per token). Additional harmonics
must be evaluated from the observed address, never inferred from C64.
The full vocabulary table is not materialized for writes/queries.
"""
from dataclasses import dataclass
import numpy as np
from ziwago.core import harmonic_microzones as h
from experiments.knowledge_core_unification.orange_morphogenesis.ordered_harmonic_binding import FREQ
from .source_atlas import _pin,_bytes_pin


@dataclass(frozen=True,init=False,eq=False)
class CanonicalPhaseSource:
    bins:np.ndarray
    basis:np.ndarray
    generation:str
    pin:str
    width:int
    vocab_size:int
    def __init__(self,bins,generation,width=512):
        _pin(generation)
        if type(width)is not int or width not in (64,256,512):raise ValueError("64/256/512D")
        z=h._canonical_bins(bins)
        if z.ndim!=3 or not len(z):raise ValueError("canonical source table")
        planes=width//16;fs=np.asarray(FREQ[:planes]);theta=2*np.pi*(np.arange(256)[:,None]*fs[None,:]%256)/256
        basis=np.stack((np.cos(theta),np.sin(theta)),axis=-1)*np.sqrt(2/256)
        raw=z.tobytes();bb=basis.tobytes()
        object.__setattr__(self,"bins",np.frombuffer(raw,dtype=np.uint8).reshape(z.shape))
        object.__setattr__(self,"basis",np.frombuffer(bb,dtype=np.float64).reshape(basis.shape))
        object.__setattr__(self,"generation",generation);object.__setattr__(self,"pin",_bytes_pin(generation,raw,bb,str(width)))
        object.__setattr__(self,"width",width//2);object.__setattr__(self,"vocab_size",len(z))

    @property
    def memory_bytes(self):return self.bins.nbytes+self.basis.nbytes

    def rows(self,ids,*,view_width=None):
        w=self.width*2 if view_width is None else view_width
        if type(w)is not int or w not in (64,256,512) or w>self.width*2:raise ValueError("valid source view width")
        i=np.asarray(ids)
        if i.dtype.kind not in "iu" or np.any(i<0)or np.any(i>=self.vocab_size):raise ValueError("canonical token IDs")
        if i.size>65536:raise ValueError("bounded source row batch")
        f=self.basis[:,:w//16][self.bins[i].reshape(-1,8,5)].sum(-3)
        # 8 modules, 8D/module/band. Keep literal 64D bands.
        H=f.reshape(i.size,8,w//64,8).transpose(0,2,1,3).reshape(i.size,w)
        z=H[:,::2]+1j*H[:,1::2];m=abs(z)
        if np.any(m<=1e-12):raise ValueError("observed phase is undefined; no fabricated coordinate")
        z/=m
        return z.reshape(i.shape+(w//2,))
