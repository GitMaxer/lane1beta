"""Directed VSA proposal only. Exact current source/edge validation remains outside signature."""
import hashlib
import numpy as np
from dataclasses import dataclass

def req(ok,msg):
    if not ok:raise ValueError(msg)
@dataclass(frozen=True,order=True)
class Edge:
    world:str;context:str;relation:str;start:str;end:str
@dataclass(frozen=True,order=True)
class Query:
    world:str;context:str;start:str;first:str;second:str;end:str;middle:str|None=None

def matches(pair,q):
    a,b=pair
    return (a.world==b.world==q.world and a.context==b.context==q.context and
            a.relation==q.first and b.relation==q.second and a.start==q.start and b.end==q.end and
            a.end==b.start and (q.middle is None or a.end==q.middle))
class Signatures:
    def __init__(self,seed,d,mode):
        self.seed=seed;self.d=d;self.mode=mode;self.cache={}
    def hv(self,*tag):
        if tag not in self.cache:
            h=hashlib.sha256(repr((self.seed,tag)).encode()).digest()
            rng=np.random.default_rng(int.from_bytes(h[:8],'little'));self.cache[tag]=rng.choice([-1,1],self.d).astype(np.int8)
        return self.cache[tag]
    def make(self,fields):
        # Same int8 byte budget and exact source metadata. Directed mode binds
        # each typed value to its positional role; bag control ignores position.
        result=np.zeros(self.d,dtype=np.int16)
        for pos,kind,val in fields:
            z=self.hv(kind,val)
            if self.mode=='directed':z=z*self.hv('position',pos)
            result+=z
        return result.astype(np.int8)
    def pair(self,p):
        a,b=p
        return self.make([(0,'world',a.world),(1,'world',b.world),(2,'context',a.context),(3,'context',b.context),
                          (4,'entity',a.start),(5,'relation',a.relation),(6,'entity',a.end),(7,'entity',b.start),(8,'relation',b.relation),(9,'entity',b.end)])
    def query(self,q):
        fields=[(0,'world',q.world),(1,'world',q.world),(2,'context',q.context),(3,'context',q.context),(4,'entity',q.start),(5,'relation',q.first),(8,'relation',q.second),(9,'entity',q.end)]
        if q.middle is not None:fields.extend(((6,'entity',q.middle),(7,'entity',q.middle)))
        return self.make(fields)
    def rank(self,candidates,q):
        x=self.query(q).astype(np.float64);m=np.stack([self.pair(p) for p in candidates]).astype(np.float64)
        sim=m@x/(np.linalg.norm(m,axis=1)*np.linalg.norm(x)+1e-12)
        return np.argsort(-sim,kind='stable'),sim
