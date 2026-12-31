"""Immutable source-only sparse role geometry allocation, exact popcount overlap."""
import numpy as np
from ..y327.sparse import selected
from ..y276.bank import canonical
def mask(key,salt):
    x=np.zeros((2,128),dtype=bool)
    for z in range(2):x[z,selected(key,z,salt)]=True
    return x
def words(x):
    return np.packbits(x.reshape(-1),bitorder='little').view('<u8').copy()
class Allocator:
    def __init__(self,mode='minimax',candidates=16):
        if mode not in ('minimax','occupancy','first','static') or type(candidates) is not int or candidates<1:raise ValueError('mode')
        self.mode=mode;self.candidates=candidates;self._records={};self._packed=[];self._uses=np.zeros((2,128),dtype=np.int64);self._withdrawn=set()
    def admit(self,key):
        k=canonical(tuple(key))
        if k in self._withdrawn:raise ValueError('retired source')
        if k in self._records:return self._records[k][1].copy()
        candidates=(None,) if self.mode=='static' else ((0,) if self.mode=='first' else range(self.candidates))
        past=np.asarray(self._packed,dtype='<u8');rank=[]
        for salt in candidates:
            x=mask(tuple(key),salt);w=words(x)
            mx=int(np.max(np.bitwise_count(past&w).sum(axis=1))) if len(past) else 0
            load=int(2*self._uses[x].sum()+16)
            score=(mx,load,salt) if self.mode=='minimax' else (load,mx,salt) if self.mode=='occupancy' else (0,0,0)
            rank.append((score,salt,x,w))
        _,salt,x,w=min(rank,key=lambda v:v[0]);self._records[k]=(salt,x.copy());self._packed.append(w);self._uses+=x
        return x.copy()
    def revoke(self,key):
        k=canonical(tuple(key))
        if k not in self._records:raise ValueError('unknown source')
        self._withdrawn.add(k)
    @property
    def size(self):return len(self._records)
