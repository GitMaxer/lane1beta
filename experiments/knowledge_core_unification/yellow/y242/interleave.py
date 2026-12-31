"""Deterministic layout-only physical interleaver for explicit affine transport."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineBlock
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.erasure import restore

@dataclass(frozen=True)
class Interleaver:
    layout:str
    permutation:tuple

    def __post_init__(self):
        require(type(self.layout) is str and len(self.layout)==64
                and all(c in '0123456789abcdef' for c in self.layout), 'transport layout digest')
        require(type(self.permutation) is tuple and len(self.permutation) in (256,512)
                and all(type(i) is int for i in self.permutation)
                and set(self.permutation)==set(range(len(self.permutation))), 'exact transport permutation')

    @classmethod
    def compile(cls,namespace,seed,block):
        require(type(block) is AffineBlock and type(seed) is int and type(namespace) is str,'explicit affine layout')
        width=len(block.vector);key=sha256(encode(['yellow.affine.interleave.v1',namespace,seed,width,[(s.key,hex(s.mask)) for s in block.slots]])).digest()
        p=tuple(sorted(range(width),key=lambda i:(sha256(key+i.to_bytes(2,'little')).digest(),i)))
        return cls(key.hex(),p)

    def encode(self,logical):
        require(type(logical) is np.ndarray and logical.shape==(len(self.permutation),) and logical.dtype.kind=='f' and np.isfinite(logical).all(),'finite width signal')
        return logical[np.asarray(self.permutation)]

    def decode(self,physical):
        require(type(physical) is np.ndarray and physical.shape==(len(self.permutation),) and physical.dtype.kind=='f' and not np.isinf(physical).any(),'width signal')
        out=np.empty_like(physical);out[np.asarray(self.permutation)]=physical;return out

    def recover(self,namespace,seed,block,physical):
        if self!=Interleaver.compile(namespace,seed,block):return None
        return restore(block.slots,seed,self.decode(physical),simplex=True)
