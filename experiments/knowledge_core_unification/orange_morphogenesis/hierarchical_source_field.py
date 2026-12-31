"""M313 source-current hierarchical semantic field, not factual inference.
Read the actual typed HDC paths via bounded composition. Broad hypernym
in-degree is source inventory metadata only, never a neighbor selector.
Unresolved branches/roles remain explicit; partial field not execution-ready.
No external vector input. Exact source authority refresh after revocation.
"""
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
import math,numpy as np
from .typed_relation_composition import TypedRelationComposition
from .knowledge_numeric_primitives import frozen

RELW={'hypernym':.8,'similar':.8,'also':.3,'attribute':.2,'antonym':-.8,'mero_part':.25,'mero_member':.25}

@dataclass(frozen=True,eq=False)
class HierarchyReceipt:
    owner_pin:str
    root:str
    width:int
    mode:str
    one_hop_limit:int
    evidence:tuple
    unresolved:tuple
    field:np.ndarray
    field_pin:str
    inferred:bool=True
    execution_permitted:bool=False

class HierarchicalSourceField:
    def __init__(self,owner,*,one_hop_limit=64,incremental_degree=False):
        if type(owner)is not TypedRelationComposition or any(k not in owner.atlas._roles for k in RELW) or type(one_hop_limit)is not int or not 1<=one_hop_limit<=256 or type(incremental_degree)is not bool:raise ValueError('typed current graph required')
        self.owner=owner;self.one_hop_limit=one_hop_limit;self.incremental_degree=incremental_degree;self._degree_pin=None;self._degree=None
    def _degrees(self,g):
        if self.incremental_degree:return self.owner._current_hypernym_degree()
        if self._degree_pin!=g:
            # Authoritative current source inventory provides only degrees.
            # Endpoints for field construction always come from HDC reads.
            self._degree=Counter(t for sid,s in self.owner._sources.items() for r,t in s.edges if r=='hypernym' and (r,t) not in self.owner._retired.get(sid,()))
            self._degree_pin=g
        return self._degree
    def read(self,sid,*,expected_pin,width=256,mode='multi'):
        o=self.owner
        if type(width)is not int or width not in (256,512,1024,2048,4096) or width>o.atlas.width or mode not in ('multi','specific'):raise ValueError('bounded hierarchy')
        with o._lock:
            if expected_pin!=o.pin() or sid not in o._sources:return None
            degree=self._degrees(expected_pin) if mode=='specific' else {};v={sid:1.};e=[];un=[];levels=[];seen={sid}
            for role,w in RELW.items():
                x=o.query(sid,(role,),expected_pin=expected_pin,frontier_limit=self.one_hop_limit);assert x is not None;e.append(x);un.extend(x.unresolved);ts={p[-1] for p in x.paths}
                for t in ts:v[t]=v.get(t,0.)+w/math.sqrt(len(ts))
                if role=='hypernym':levels.append(ts-{sid});seen|=ts
            for depth in (2,3):
                x=o.query(sid,('hypernym',)*depth,expected_pin=expected_pin);assert x is not None;e.append(x);un.extend(x.unresolved);ts={p[-1] for p in x.paths}-seen;levels.append(ts);seen|=ts
                for t in ts:
                    w=(.6 if depth==2 else .35)/math.sqrt(len(ts));w*=1/math.sqrt(1+math.log1p(degree[t])) if mode=='specific' else 1.;v[t]=v.get(t,0.)+w
            if mode=='specific':
                for t in levels[0]:v[t]-=.8/math.sqrt(len(levels[0]))*(1-1/math.sqrt(1+math.log1p(degree[t])))
            # Keep deterministic ordering independent of hash seed.
            ts=sorted(v);h=np.asarray([v[t] for t in ts],dtype=np.float64)@o.atlas.key_rows([o.atlas.index[t] for t in ts],0,width).astype(np.float64);n=float(np.linalg.norm(h));h=frozen(h/n if n>0 else h);fp=sha256(np.asarray(h,dtype='<f8').tobytes()).hexdigest()
            if expected_pin!=o.pin():return None
            return HierarchyReceipt(expected_pin,sid,width,mode,self.one_hop_limit,tuple(e),tuple(un),h,fp)
    def verify(self,receipt,*,expected_pin):
        if type(receipt)is not HierarchyReceipt or receipt.owner_pin!=expected_pin or receipt.one_hop_limit!=self.one_hop_limit or not receipt.inferred or receipt.execution_permitted:return False
        x=self.read(receipt.root,expected_pin=expected_pin,width=receipt.width,mode=receipt.mode);return x is not None and x.evidence==receipt.evidence and x.unresolved==receipt.unresolved and x.field_pin==receipt.field_pin and np.array_equal(x.field,receipt.field)
