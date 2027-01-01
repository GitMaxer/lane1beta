"""A37 source-current category geometry, local member sums, frozen anchors.

Cluster ID is an inferred geometric category, NOT an observed semantic
class. Observed C and source witness remain separate; no native authority.
"""
from dataclasses import dataclass
from secrets import token_hex
from threading import RLock
import numpy as np
from .geometry import immutable
from .source_atlas import _text,_pin,_bytes_pin
from .adaptive_categories import unit

@dataclass(frozen=True,init=False,eq=False)
class ObservedGeometry:
    source:str
    witness:str
    chart:str
    vector:np.ndarray
    def __init__(self,source,witness,chart,vector):
        _text(source);_pin(witness);_pin(chart);v=np.asarray(vector,dtype=float)
        if v.shape!=(64,)or not np.isfinite(v).all()or np.linalg.norm(v)<=1e-12:raise ValueError("finite observed C64")
        object.__setattr__(self,"source",source);object.__setattr__(self,"witness",witness);object.__setattr__(self,"chart",chart)
        object.__setattr__(self,"vector",immutable(v))

    @property
    def digest(self):return _bytes_pin(self.source,self.witness,self.chart,self.vector.tobytes())

@dataclass(frozen=True)
class CategoryLease:
    session:str
    identity:str
    revision:int
    source:str
    chart:str
    category:int|None
    execution_permitted:bool=False

@dataclass(frozen=True,eq=False)
class _Record:
    observation:ObservedGeometry
    revision:int
    category:int|None

class SourceCategories:
    def __init__(self,chart,anchors,threshold,max_active):
        _pin(chart);a=unit(anchors)
        if a.ndim!=2 or a.shape[1]!=64 or not -1<=threshold<=1 or type(max_active)is not int or len(a)>max_active:
            raise ValueError("bounded anchored categories")
        self.chart=chart;self.threshold=float(threshold);self.max_active=max_active
        self._anchors=immutable(a);self._centers={i:immutable(v)for i,v in enumerate(a)}
        self._old=len(a);self._next=len(a);self._records={};self._members={};self._retired=set();self._used_witness=set()
        self._session=token_hex(32);self._lock=RLock()

    def _lease(self,identity,row):
        return CategoryLease(self._session,identity,row.revision,row.observation.digest,self.chart,row.category)

    def _require(self,l):
        if type(l)is not CategoryLease or type(l.revision)is not int or any(type(x)is not str for x in (l.session,l.identity,l.source,l.chart))or (l.category is not None and type(l.category)is not int)or l.execution_permitted is not False:
            raise ValueError("exact observation lease")
        r=self._records.get(l.identity)
        if r is None or l!=self._lease(l.identity,r):raise ValueError("stale or foreign")
        return r

    def _validate(self,o):
        if type(o)is not ObservedGeometry or o.chart!=self.chart or o.witness in self._used_witness:
            raise ValueError("current chart and fresh declared source witness")

    def _center(self,members):
        # Canonical sorted source identity summation. A zero resultant
        # removes category rather than inventing a direction.
        total=np.sum([members[k]for k in sorted(members)],axis=0)
        if np.linalg.norm(total)<=1e-12:raise ValueError("undefined resultant")
        return immutable(unit(total))

    def _stage(self,identity,observation,revision,old=None):
        """Only affected dynamic member sets/centers rewritten; stage first."""
        centers=self._centers.copy();members=self._members.copy();nxt=self._next
        if old is not None and old.category is not None and old.category>=self._old:
            cat=old.category;m=members[cat].copy();del m[identity]
            if m:members[cat]=m;centers[cat]=self._center(m)
            else:del members[cat];del centers[cat]
        z=unit(observation.vector)
        if centers:
            ids=sorted(centers);scores=np.asarray([centers[k]@z for k in ids]);j=int(scores.argmax());cat=ids[j] if scores[j]>=self.threshold else None
        else:cat=None
        if cat is None and len(centers)<self.max_active:
            cat=nxt;nxt+=1;members[cat]={identity:z};centers[cat]=self._center(members[cat])
        elif cat is not None and cat>=self._old:
            m=members[cat].copy();m[identity]=z;members[cat]=m;centers[cat]=self._center(m)
        return centers,members,nxt,_Record(observation,revision,cat)

    def register(self,identity,o):
        identity=_text(identity)
        with self._lock:
            if identity in self._records or identity in self._retired:raise ValueError("identity already observed")
            self._validate(o);c,m,n,r=self._stage(identity,o,0)
            self._centers=c;self._members=m;self._next=n;self._records[identity]=r;self._used_witness.add(o.witness)
            return self._lease(identity,r)

    def revise(self,l,o):
        with self._lock:
            old=self._require(l);self._validate(o);c,m,n,r=self._stage(l.identity,o,old.revision+1,old)
            self._centers=c;self._members=m;self._next=n;self._records[l.identity]=r;self._used_witness.add(o.witness)
            return self._lease(l.identity,r)

    def retire(self,l):
        with self._lock:
            r=self._require(l);cat=r.category
            if cat is not None and cat>=self._old:
                m=self._members[cat].copy();del m[l.identity]
                if m:c=self._center(m);self._members[cat]=m;self._centers[cat]=c
                else:del self._members[cat];del self._centers[cat]
            del self._records[l.identity];self._retired.add(l.identity)

    def read(self,l):
        with self._lock:return self._require(l).observation.vector

    def centers(self):
        with self._lock:return {k:v for k,v in self._centers.items()}

    def verify(self):
        with self._lock:
            if any(not np.array_equal(self._centers[i],self._anchors[i])for i in range(self._old)):return False
            for k,m in self._members.items():
                if not m or k<self._old or not np.array_equal(self._center(m),self._centers[k]):return False
                if any(self._records[i].category!=k or not np.array_equal(m[i],unit(self._records[i].observation.vector))for i in m):return False
            return all(r.category is None or r.category<self._old or i in self._members.get(r.category,{})for i,r in self._records.items())
