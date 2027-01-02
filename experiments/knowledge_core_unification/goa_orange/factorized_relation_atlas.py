"""Exact actor-intersection typed direct relation atlas.

Experimental explicit observed endpoint inventory; no factual authority or
graph expansion. Mask-equivalent actor groups aggregate exact dyadic sums.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from fractions import Fraction
from itertools import combinations
import numpy as np

def _hex(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)

def _binding(v):
    return sha256(repr((v.actor,v.context,v.source_sha,v.target_sha)).encode()+np.asarray(v.coordinate,dtype='<f8').tobytes()).hexdigest()

def _int_bytes(v):
    return max(1,(int(v).bit_length()+8)//8) # signed payload

@dataclass(frozen=True)
class ObservedEndpoint:
    actor:int
    context:str
    source_sha:str
    target_sha:str
    coordinate:tuple[float,...]
    binding_sha:str=field(init=False)
    def __post_init__(self):
        if type(self.actor)is not int or type(self.context)is not str or not self.context or not _hex(self.source_sha)or not _hex(self.target_sha)or type(self.coordinate)is not tuple or not 1<=len(self.coordinate)<=128 or not np.isfinite(self.coordinate).all()or (np.abs(self.coordinate)>1e8).any():raise ValueError('explicit bounded observed endpoint')
        x=np.asarray(self.coordinate,dtype='<f8');b=sha256(repr((self.actor,self.context,self.source_sha,self.target_sha)).encode()+x.tobytes()).hexdigest();object.__setattr__(self,'binding_sha',b)
        object.__setattr__(self,'coordinate',tuple(map(float,x)))

@dataclass(frozen=True)
class RelationCandidate:
    status:str
    displacement:tuple=()
    actors:tuple=()
    evidence:tuple=()
    execution_permitted:bool=field(default=False,init=False)

def _exp(x):
    return float(x).as_integer_ratio()[1].bit_length()-1

def _integer(x,e):
    n,d=float(x).as_integer_ratio();k=d.bit_length()-1
    if k>e:raise ArithmeticError('insufficient dyadic scale')
    return n<<(e-k)

def _mean(values,n,exponents):
    # Correctly rounded binary64 of exact rational sum / n.
    return tuple(float(Fraction(int(v),int(n)<<int(e)))for v,e in zip(values,exponents,strict=True))

class Inventory:
    def __init__(self,records,min_groups=1):
        records=tuple(records)
        if not records or any(type(v)is not ObservedEndpoint or v.binding_sha!=_binding(v) for v in records)or len({(v.actor,v.context)for v in records})!=len(records)or type(min_groups)is not int or min_groups<1:raise ValueError('explicit distinct observed endpoint inventory')
        self.actors=tuple(sorted({v.actor for v in records}));self.contexts=tuple(sorted({v.context for v in records}));self.d=len(records[0].coordinate);self.min_groups=min_groups
        if any(len(v.coordinate)!=self.d for v in records):raise ValueError('endpoint widths')
        self.actor_index={u:i for i,u in enumerate(self.actors)};self.context_index={c:i for i,c in enumerate(self.contexts)}
        self.evidence={(v.actor,v.context):(v.source_sha,v.target_sha,v.binding_sha)for v in records};self.context_actor_masks={c:0 for c in self.contexts};self.actor_context_masks={u:0 for u in self.actors}
        for v in records:
            self.context_actor_masks[v.context]|=1<<self.actor_index[v.actor];self.actor_context_masks[v.actor]|=1<<self.context_index[v.context]
        self.actor_mask_bytes=(len(self.actors)+7)//8;self.context_mask_bytes=(len(self.contexts)+7)//8
    @property
    def manifest_bytes(self):
        # Shared unique source/target SHA and normalized binding per endpoint,
        # explicit actor/context IDs and exact observed presence masks.
        return sum(len(str(u).encode())+2 for u in self.actors)+sum(len(c.encode())+2 for c in self.contexts)+len(self.evidence)*(96+6)
    @property
    def mask_cache_bytes(self):
        return len(self.contexts)*self.actor_mask_bytes+len(self.actors)*self.context_mask_bytes
    def actors_for(self,mask):
        return tuple(v for i,v in enumerate(self.actors)if (mask>>i)&1)
    def receipt(self,a,b,mask,values,status='numeric_candidate_only',with_evidence=True):
        actors=self.actors_for(mask)
        if len(actors)<self.min_groups:return RelationCandidate('insufficient_shared_actors',actors=actors)
        ev=tuple((u,self.evidence[u,a],self.evidence[u,b])for u in actors)if with_evidence else ()
        return RelationCandidate(status,tuple(values),actors,ev)
    def _checked_pair(self,a,b):
        if type(a)is not str or type(b)is not str or a==b or a not in self.context_index or b not in self.context_index:raise ValueError('explicit distinct known context pair')
        return (a,b,1)if a<b else(b,a,-1)
    @property
    def pair_count(self):return sum((self.context_actor_masks[a]&self.context_actor_masks[b]).bit_count()>=self.min_groups for a,b in combinations(self.contexts,2))

class FactorizedAtlas(Inventory):
    """Mask-equivalent actor classes; one exact sum per observed context/class.
    Does not retain individual coordinate exemplars. Revisions require old
    exact observed record (digest revalidated) and new explicit record.
    """
    def __init__(self,records,min_groups=1):
        records=tuple(records);super().__init__(records,min_groups)
        self.exponents=tuple(max(_exp(v.coordinate[j])for v in records)for j in range(self.d));self.classes={};self.sums={}
        for u,mask in self.actor_context_masks.items():self.classes[mask]=self.classes.get(mask,0)|(1<<self.actor_index[u])
        for v in records:
            k=(self.actor_context_masks[v.actor],v.context);z=self.sums.setdefault(k,[0]*self.d)
            for j,x in enumerate(v.coordinate):z[j]+=_integer(x,self.exponents[j])
    @property
    def model_bytes(self):
        # Minimal signed integer payload + two-byte length, exact exponent,
        # class presence/group bit masks. Context summation slots implicit in
        # sorted mask/context order, no hidden exemplar matrix.
        return 2*self.d+len(self.classes)*(self.context_mask_bytes+self.actor_mask_bytes)+sum(sum(_int_bytes(x)+2 for x in z)for z in self.sums.values())
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);bits=(1<<self.context_index[a])|(1<<self.context_index[b]);mask=0;z=[0]*self.d
        for k,m in self.classes.items():
            if k&bits!=bits:continue
            mask|=m;A=self.sums[k,a];B=self.sums[k,b]
            for j in range(self.d):z[j]+=sign*(B[j]-A[j])
        n=mask.bit_count()
        if n<self.min_groups:return RelationCandidate('insufficient_shared_actors',actors=self.actors_for(mask))
        # Convert canonical orientation first; sign reversal bitwise exact
        # excluding signed-zero equivalence.
        if sign<0:
            z=[-v for v in z];values=tuple(-x for x in _mean(z,n,self.exponents));a,b=b,a
        else:values=_mean(z,n,self.exponents)
        return self.receipt(a,b,mask,values,with_evidence=with_evidence)
    def revise_value(self,old,new):
        if type(old)is not ObservedEndpoint or type(new)is not ObservedEndpoint or (old.actor,old.context)!=(new.actor,new.context)or len(new.coordinate)!=self.d or old.binding_sha!=_binding(old)or new.binding_sha!=_binding(new)or self.evidence.get((old.actor,old.context))!=(old.source_sha,old.target_sha,old.binding_sha):raise ValueError('exact current old endpoint required; availability changes require full actor inventory')
        # Fixed source geometry/normalizer; widen exact arithmetic scale only
        # if a new represented scalar requires it. Other sums stay the same
        # exact rationals; other relations remain bitwise identical.
        e=tuple(max(v,_exp(x))for v,x in zip(self.exponents,new.coordinate,strict=True));rescaled=sum(a!=b for a,b in zip(e,self.exponents,strict=True))
        if rescaled:
            for z in self.sums.values():
                for j,(a,b)in enumerate(zip(self.exponents,e,strict=True)):z[j]<<=b-a
        self.exponents=e;k=(self.actor_context_masks[old.actor],old.context);z=self.sums[k]
        for j,(a,b)in enumerate(zip(old.coordinate,new.coordinate,strict=True)):z[j]+=_integer(b,e[j])-_integer(a,e[j])
        self.evidence[old.actor,old.context]=(new.source_sha,new.target_sha,new.binding_sha)
        return dict(changed_context=old.context,changed_sum_slots=1,rescaled_coordinates=rescaled,rescaled_sum_slots=len(self.sums)if rescaled else 0)

class ExemplarAtlas(Inventory):
    def __init__(self,records,min_groups=1):
        records=tuple(records);super().__init__(records,min_groups);self.exponents=tuple(max(_exp(v.coordinate[j])for v in records)for j in range(self.d));self.values={(v.actor,v.context):v.coordinate for v in records}
    @property
    def model_bytes(self):return len(self.values)*self.d*8+2*self.d
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);mask=self.context_actor_masks[a]&self.context_actor_masks[b];actors=self.actors_for(mask);n=len(actors)
        if n<self.min_groups:return RelationCandidate('insufficient_shared_actors',actors=actors)
        z=[0]*self.d
        for u in actors:
            for j,(x,y)in enumerate(zip(self.values[u,a],self.values[u,b],strict=True)):z[j]+=_integer(y,self.exponents[j])-_integer(x,self.exponents[j])
        v=_mean(z,n,self.exponents)
        if sign<0:v=tuple(-x for x in v);a,b=b,a
        return self.receipt(a,b,mask,v,with_evidence=with_evidence)
    def revise_value(self,old,new):
        if type(old)is not ObservedEndpoint or type(new)is not ObservedEndpoint or (old.actor,old.context)!=(new.actor,new.context)or len(new.coordinate)!=self.d or old.binding_sha!=_binding(old)or new.binding_sha!=_binding(new)or self.evidence.get((old.actor,old.context))!=(old.source_sha,old.target_sha,old.binding_sha):raise ValueError('exact current old endpoint required')
        e=tuple(max(v,_exp(x))for v,x in zip(self.exponents,new.coordinate,strict=True));changed=sum(a!=b for a,b in zip(e,self.exponents,strict=True));self.exponents=e;self.values[old.actor,old.context]=new.coordinate
        self.evidence[old.actor,old.context]=(new.source_sha,new.target_sha,new.binding_sha)
        return dict(changed_context=old.context,changed_sum_slots=0,changed_raw_slots=1,rescaled_coordinates=changed,rescaled_sum_slots=0)

class DenseAtlas(Inventory):
    """Strong exact actor-matched rounded pair table, optional explicit budget."""
    def __init__(self,records,min_groups=1,*,budget=None,utility=None):
        records=tuple(records);super().__init__(records,min_groups);raw=ExemplarAtlas(records,min_groups);self.table={};keys=list(combinations(self.contexts,2))
        if utility is None:keys.sort(key=lambda k:(-(self.context_actor_masks[k[0]]&self.context_actor_masks[k[1]]).bit_count(),k))
        else:keys.sort(key=lambda k:(-utility.get(k,-float('inf')),k))
        cost=0
        for a,b in keys:
            mask=self.context_actor_masks[a]&self.context_actor_masks[b];n=mask.bit_count();extra=self.d*8+self.actor_mask_bytes+4
            if n<min_groups or budget is not None and cost+extra>budget:continue
            v=raw.query(a,b,with_evidence=False);self.table[a,b]=(v.displacement,mask);cost+=extra
        self.model_bytes=cost
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);z=self.table.get((a,b));mask=self.context_actor_masks[a]&self.context_actor_masks[b]
        if z is None:return RelationCandidate('insufficient_shared_actors'if mask.bit_count()<self.min_groups else'pair_not_allocated',actors=self.actors_for(mask))
        v,mask=z
        if sign<0:v=tuple(-x for x in v);a,b=b,a
        return self.receipt(a,b,mask,v,with_evidence=with_evidence)

class StaticEndpointAtlas(Inventory):
    """Unmatched endpoint averages, not a paired relation estimator."""
    def __init__(self,records,min_groups=1):
        records=tuple(records);super().__init__(records,min_groups);self.means={}
        for c in self.contexts:
            v=[r.coordinate for r in records if r.context==c];self.means[c]=np.mean(v,axis=0)
    @property
    def model_bytes(self):return len(self.contexts)*self.d*8
    def query(self,a,b,*,with_evidence=False):
        a,b,sign=self._checked_pair(a,b);mask=self.context_actor_masks[a]&self.context_actor_masks[b];v=tuple(map(float,self.means[b]-self.means[a]))
        if sign<0:v=tuple(-x for x in v);a,b=b,a
        # Does not claim observed paired provenance for the numerical mean.
        return self.receipt(a,b,mask,v,status='unmatched_endpoint_estimate',with_evidence=False)

class DenseSumAtlas(Inventory):
    """Strong exact incrementally revisable dense pair numerator table.
    Logical payload includes exact sums rather than only rounded means.
    """
    def __init__(self,records,min_groups=1):
        records=tuple(records);super().__init__(records,min_groups)
        self.exponents=tuple(max(_exp(v.coordinate[j])for v in records)for j in range(self.d));values={(v.actor,v.context):v.coordinate for v in records};self.table={}
        for a,b in combinations(self.contexts,2):
            mask=self.context_actor_masks[a]&self.context_actor_masks[b]
            if mask.bit_count()<min_groups:continue
            z=[0]*self.d
            for u in self.actors_for(mask):
                for j,(x,y)in enumerate(zip(values[u,a],values[u,b],strict=True)):z[j]+=_integer(y,self.exponents[j])-_integer(x,self.exponents[j])
            self.table[a,b]=(z,mask)
    @property
    def model_bytes(self):return 2*self.d+sum(sum(_int_bytes(v)+2 for v in z)+self.actor_mask_bytes+4 for z,m in self.table.values())
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);z=self.table.get((a,b));mask=self.context_actor_masks[a]&self.context_actor_masks[b]
        if z is None:return RelationCandidate('insufficient_shared_actors',actors=self.actors_for(mask))
        v,mask=z;out=_mean(v,mask.bit_count(),self.exponents)
        if sign<0:out=tuple(-x for x in out);a,b=b,a
        return self.receipt(a,b,mask,out,with_evidence=with_evidence)
    def revise_value(self,old,new):
        if type(old)is not ObservedEndpoint or type(new)is not ObservedEndpoint or (old.actor,old.context)!=(new.actor,new.context)or len(new.coordinate)!=self.d or old.binding_sha!=_binding(old)or new.binding_sha!=_binding(new)or self.evidence.get((old.actor,old.context))!=(old.source_sha,old.target_sha,old.binding_sha):raise ValueError('exact current old endpoint required')
        e=tuple(max(v,_exp(x))for v,x in zip(self.exponents,new.coordinate,strict=True));rescaled=sum(a!=b for a,b in zip(e,self.exponents,strict=True))
        if rescaled:
            for z,m in self.table.values():
                for j,(a,b)in enumerate(zip(self.exponents,e,strict=True)):z[j]<<=b-a
        self.exponents=e;delta=[_integer(b,q)-_integer(a,q)for a,b,q in zip(old.coordinate,new.coordinate,e,strict=True)];bit=1<<self.actor_index[old.actor];slots=0
        for (a,b),(z,m) in self.table.items():
            if old.context not in (a,b)or not m&bit:continue
            sign=1 if old.context==b else -1
            for j in range(self.d):z[j]+=sign*delta[j]
            slots+=1
        self.evidence[old.actor,old.context]=(new.source_sha,new.target_sha,new.binding_sha)
        return dict(changed_context=old.context,changed_sum_slots=slots,rescaled_coordinates=rescaled,rescaled_sum_slots=len(self.table)if rescaled else 0)

def _packed_class_bytes(slots,d):
    # All slots in a class share per-coordinate signed width; one uint16
    # width per dimension, fixed-stride exact integer payload.
    if not slots:return 0
    widths=[max(_int_bytes(z[j])for z in slots)for j in range(d)]
    return 2*d+len(slots)*sum(widths)

class HybridMaskedAtlas(Inventory):
    """Exact dyadic class summaries for repeated masks, raw exemplars only
    for a class whose actual fixed-stride sum encoding is larger. Both remain
    exact same actor-intersection estimator; no invented absent endpoint."""
    def __init__(self,records,min_groups=1,*,hybrid=True):
        records=tuple(records);super().__init__(records,min_groups)
        if type(hybrid)is not bool:raise ValueError('explicit hybrid policy')
        self.exponents=tuple(max(_exp(v.coordinate[j])for v in records)for j in range(self.d));self.classes={};self.sums={};self.raw={};self.class_kind={}
        for u,mask in self.actor_context_masks.items():self.classes[mask]=self.classes.get(mask,0)|(1<<self.actor_index[u])
        by={}
        for v in records:
            k=self.actor_context_masks[v.actor];by.setdefault(k,[]).append(v)
        for k,rr in by.items():
            sums={}
            for v in rr:
                z=sums.setdefault(v.context,[0]*self.d)
                for j,x in enumerate(v.coordinate):z[j]+=_integer(x,self.exponents[j])
            sb=_packed_class_bytes(tuple(sums.values()),self.d);rb=len(rr)*self.d*8
            if hybrid and rb<sb:
                self.class_kind[k]='raw';self.raw.update({(v.actor,v.context):v.coordinate for v in rr})
            else:
                self.class_kind[k]='sum';self.sums.update({(k,c):z for c,z in sums.items()})
    @property
    def model_bytes(self):
        return 2*self.d+len(self.classes)*(self.context_mask_bytes+self.actor_mask_bytes+1)+sum(_packed_class_bytes(tuple(z for (k,c),z in self.sums.items()if k==m),self.d)for m in self.classes if self.class_kind[m]=='sum')+len(self.raw)*self.d*8
    def query(self,a,b,*,with_evidence=True):
        a,b,sign=self._checked_pair(a,b);bits=(1<<self.context_index[a])|(1<<self.context_index[b]);mask=0;z=[0]*self.d
        for k,m in self.classes.items():
            if k&bits!=bits:continue
            mask|=m
            if self.class_kind[k]=='sum':
                A=self.sums[k,a];B=self.sums[k,b]
                for j in range(self.d):z[j]+=B[j]-A[j]
            else:
                for u in self.actors_for(m):
                    for j,(x,y)in enumerate(zip(self.raw[u,a],self.raw[u,b],strict=True)):z[j]+=_integer(y,self.exponents[j])-_integer(x,self.exponents[j])
        if mask.bit_count()<self.min_groups:return RelationCandidate('insufficient_shared_actors',actors=self.actors_for(mask))
        values=_mean(z,mask.bit_count(),self.exponents)
        if sign<0:values=tuple(-x for x in values);a,b=b,a
        return self.receipt(a,b,mask,values,with_evidence=with_evidence)
    def revise_value(self,old,new):
        if type(old)is not ObservedEndpoint or type(new)is not ObservedEndpoint or (old.actor,old.context)!=(new.actor,new.context)or len(new.coordinate)!=self.d or old.binding_sha!=_binding(old)or new.binding_sha!=_binding(new)or self.evidence.get((old.actor,old.context))!=(old.source_sha,old.target_sha,old.binding_sha):raise ValueError('exact current old endpoint required')
        e=tuple(max(v,_exp(x))for v,x in zip(self.exponents,new.coordinate,strict=True));rescaled=sum(a!=b for a,b in zip(e,self.exponents,strict=True))
        if rescaled:
            for z in self.sums.values():
                for j,(a,b)in enumerate(zip(self.exponents,e,strict=True)):z[j]<<=b-a
        self.exponents=e;k=self.actor_context_masks[old.actor]
        if self.class_kind[k]=='raw':
            self.raw[old.actor,old.context]=new.coordinate;sum_slots=0;raw_slots=1
        else:
            z=self.sums[k,old.context]
            for j,(a,b)in enumerate(zip(old.coordinate,new.coordinate,strict=True)):z[j]+=_integer(b,e[j])-_integer(a,e[j])
            sum_slots=1;raw_slots=0
        self.evidence[old.actor,old.context]=(new.source_sha,new.target_sha,new.binding_sha)
        return dict(changed_context=old.context,changed_sum_slots=sum_slots,changed_raw_slots=raw_slots,rescaled_coordinates=rescaled,rescaled_sum_slots=len(self.sums)if rescaled else 0)

@dataclass(frozen=True)
class StorageSelection:
    model:object
    kind:str
    candidate_bytes:tuple
    mutable:bool
    execution_permitted:bool=field(default=False,init=False)

def select_minimum_storage(records,min_groups=1,*,mutable=False):
    """Explicit memory-first exact representation selection. Build overhead
    charged by caller. Immutable dense rounded table is never used for
    revision; mutable options all exact current-old record transformations.
    """
    if type(mutable)is not bool:raise ValueError('explicit storage policy')
    records=tuple(records);hy=HybridMaskedAtlas(records,min_groups);exemplar_bytes=len(records)*hy.d*8+2*hy.d
    if mutable:
        ds=DenseSumAtlas(records,min_groups);dense_bytes=ds.model_bytes;kind='dense_sum'
    else:
        ds=None;dense_bytes=hy.pair_count*(hy.d*8+hy.actor_mask_bytes+4);kind='dense'
    candidates=((kind,dense_bytes),('hybrid',hy.model_bytes),('exemplar',exemplar_bytes))
    selected,n=min(candidates,key=lambda v:v[1]) # stable tie favors dense
    m=(ds if mutable else DenseAtlas(records,min_groups))if selected==kind else hy if selected=='hybrid'else ExemplarAtlas(records,min_groups)
    if m.model_bytes!=n:raise ArithmeticError('representation accounting')
    return StorageSelection(m,selected,candidates,mutable)

def exact_candidate_equal(a,b):
    return a==b and np.asarray(a.displacement,dtype='<f8').tobytes()==np.asarray(b.displacement,dtype='<f8').tobytes()
