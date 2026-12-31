"""M365 structural descendant specificity layered on qualified HDC paths.
Resnik-inspired observed taxonomy broadness proxy, NOT corpus IC itself.
Reverse source inventory computes only weights, never selects/retrieves
relation endpoints. Current owner pin protects all derived fields.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np
from .hierarchical_source_field import HierarchicalSourceField,HierarchyReceipt,RELW
from .knowledge_numeric_primitives import frozen
class DescendantIndex:
    def __init__(self,owner,*,expected_pin):
        with owner._lock:
            if owner.pin()!=expected_pin:raise ValueError('current owner required')
            self.owner=owner;self.pin=expected_pin;self.reverse=defaultdict(set);self.cache={}
            for s,r in owner._sources.items():
                for role,t in r.edges:
                    if role=='hypernym' and (role,t) not in owner._retired.get(s,()):self.reverse[t].add(s)
    def count(self,s,depth,*,expected_pin):
        o=self.owner
        with o._lock:
            if expected_pin!=self.pin or o.pin()!=self.pin:return None
            if type(depth)is not int or not 1<=depth<=64 or s not in o.atlas.index:raise ValueError('bounded observed descendant depth')
            k=(s,depth)
            if k not in self.cache:
                # Depth=1 matches original observed direct degree exactly.
                if depth==1:n=len(self.reverse.get(s,()))
                else:
                    seen={s};front={s}
                    for _ in range(depth):
                        nxt={u for t in front for u in self.reverse.get(t,())}-seen
                        if not nxt:break
                        seen|=nxt;front=nxt
                    n=len(seen)-1
                self.cache[k]=n
            return self.cache[k]
@dataclass(frozen=True,eq=False)
class SpecificityReceipt:
    owner_pin:str
    source:HierarchyReceipt
    depth:int
    weighting:str
    field:np.ndarray
    field_pin:str
    inferred:bool=True
    execution_permitted:bool=False
class DescendantSpecificityField:
    def __init__(self,base,*,expected_pin):
        if type(base)is not HierarchicalSourceField:raise ValueError('canonical hierarchy owner')
        self.base=base;self.index=DescendantIndex(base.owner,expected_pin=expected_pin)
    def read(self,x,*,expected_pin,depth=3,weighting='inverse'):
        if type(x)is not HierarchyReceipt or x.mode!='specific' or type(depth)is not int or not 1<=depth<=64 or weighting not in ('inverse','ic'):raise ValueError('bounded source specificity')
        o=self.base.owner
        with o._lock:
            if expected_pin!=self.index.pin or o.pin()!=expected_pin or not self.base.verify(x,expected_pin=expected_pin):return None
            def factor(t):
                n=self.index.count(t,depth,expected_pin=expected_pin)
                if weighting=='inverse':return 1/math.sqrt(1+math.log1p(n))
                N=len(o.atlas.ids);return math.sqrt(max(0.,math.log((N+1)/(n+1)))/math.log(N+1))
            v={x.root:1.};seen={x.root};levels=[]
            for (role,w),q in zip(RELW.items(),x.evidence):
                ts={p[-1] for p in q.paths}
                for t in ts:v[t]=v.get(t,0.)+w/math.sqrt(len(ts))
                if role=='hypernym':levels.append(ts-{x.root});seen|=ts
            for d,q in zip((2,3),x.evidence[-2:]):
                ts={p[-1] for p in q.paths}-seen;levels.append(ts);seen|=ts
                for t in ts:v[t]=v.get(t,0.)+((.6 if d==2 else .35)/math.sqrt(len(ts)))*factor(t)
            for t in levels[0]:v[t]-=.8/math.sqrt(len(levels[0]))*(1-factor(t))
            ts=sorted(v);h=np.asarray([v[t]for t in ts],float)@o.atlas.key_rows([o.atlas.index[t]for t in ts],0,x.width).astype(float);n=float(np.linalg.norm(h));h=frozen(h/n if n>0 else h)
            return SpecificityReceipt(expected_pin,x,depth,weighting,h,sha256(np.asarray(h,dtype='<f8').tobytes()).hexdigest())
    def verify(self,z,*,expected_pin):
        if type(z)is not SpecificityReceipt or z.owner_pin!=expected_pin or not z.inferred or z.execution_permitted:return False
        x=self.read(z.source,expected_pin=expected_pin,depth=z.depth,weighting=z.weighting);return x is not None and x.field_pin==z.field_pin and np.array_equal(x.field,z.field)
