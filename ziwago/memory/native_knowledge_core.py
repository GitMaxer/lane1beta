"""Owner-local, bounded typed HKB and adaptive activation.

Canonical fields occupy exactly 64 real coordinates within each 256/512D
page. Interactions have independent address ranges. No token IDs, answer
strings, decoder scores or target vocabulary are accepted by this module.
A physical observer is responsible for authenticating its event receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Protocol

import numpy as np

ROLES = ("object", "relation", "context")
PAIRS = ((0, 1), (0, 2), (1, 2))


def frozen(x, shape=None):
    a = np.asarray(x, dtype="<f4")
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError("invalid finite geometry")
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype="<f4").reshape(a.shape)


def unit(x):
    a = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n <= 1e-12:
        raise ValueError("nonzero finite geometry required")
    return frozen(a / n)


def digest(x):
    return sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def number(x, lo=0., hi=1.):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int,float,np.number)) or not math.isfinite(float(x)) or not lo <= float(x) <= hi:
        raise ValueError("invalid bounded real")
    return float(x)


def integer(x, lo=0):
    if type(x) is not int or x < lo:
        raise ValueError("invalid integer")
    return x


@dataclass(frozen=True)
class Layout:
    roles: tuple[int, int, int] = (24,24,16)
    width: int = 256

    def __post_init__(self):
        if (len(self.roles)!=3 or any(type(x) is not int or x < 2 or x%2 for x in self.roles)
                or sum(self.roles)!=64 or self.width not in (256,512)):
            raise ValueError("three even role widths totalling 64; page 256 or 512")

    @property
    def pairs(self):
        return (64,64,64) if self.width == 256 else (128,160,160)

    @property
    def slices(self):
        ds = self.roles + self.pairs
        offsets = np.cumsum((0,)+ds)
        return tuple(slice(int(a),int(b)) for a,b in zip(offsets[:-1],offsets[1:]))

    @property
    def names(self):
        return ROLES+tuple(ROLES[i]+"×"+ROLES[j] for i,j in PAIRS)


@dataclass(frozen=True, eq=False)
class HarmonicCode:
    layout: Layout
    fields: tuple[np.ndarray,...]

    def __post_init__(self):
        if len(self.fields)!=3: raise ValueError("three fields required")
        fs=tuple(frozen(v,(n,)) for v,n in zip(self.fields,self.layout.roles))
        if any(abs(float(np.linalg.norm(v))-1)>3e-6 for v in fs):
            raise ValueError("canonical role fields must be unit vectors")
        object.__setattr__(self,"fields",fs)

    @classmethod
    def from_fields(cls,layout,fields):
        return cls(layout,tuple(unit(v) for v in fields))

    @property
    def fingerprint(self):
        return digest(np.concatenate(self.fields))

    def bind(self, role, quarter_turns):
        """Exact orthogonal quarter-turn per harmonic plane, reversible."""
        i=ROLES.index(role); k=integer(quarter_turns % 4)
        p=self.fields[i].reshape(-1,2)
        a,b=p[:,0],p[:,1]
        z=(p if k==0 else np.stack((-b,a),1) if k==1 else -p if k==2 else np.stack((b,-a),1))
        fs=list(self.fields);fs[i]=z.reshape(-1)
        return HarmonicCode(self.layout,tuple(fs))

    def replace(self, role, value):
        fs=list(self.fields);fs[ROLES.index(role)]=unit(value)
        return HarmonicCode(self.layout,tuple(fs))


class InteractionOperator(Protocol):
    """Blue/ASAP extension seam: identical layout, no mutation or target input."""
    name: str
    def pair(self, left, right, pair_index: int) -> np.ndarray: ...


class CountSketchInteraction:
    """Same signed hash maps for FFT and sparse direct convolution.

    Direct backend enumerates nonzero CountSketch bins, not a dense outer
    product. FFT and direct map to the SAME coordinates and amplitudes.
    """
    def __init__(self,layout=Layout(),seed=339,backend="direct"):
        if backend not in ("direct","fft","auto"): raise ValueError("unknown backend")
        self.layout=layout;self.seed=integer(seed);self.name=backend
        rng=np.random.default_rng(seed)
        def immutable(a):
            return np.frombuffer(a.tobytes(),dtype=a.dtype)
        self.maps=tuple(tuple((immutable(rng.integers(0,w,layout.roles[k],dtype=np.int64)),
                               immutable(rng.choice(np.array([-1.,1.]),layout.roles[k])))
                              for k in ij) for w,ij in zip(layout.pairs,PAIRS))

    @property
    def mapping_bytes(self):
        return sum(h.nbytes+s.nbytes for pair in self.maps for h,s in pair)

    def pair(self,left,right,pair_index):
        k=integer(pair_index)
        if k>=3: raise ValueError("pair index")
        w=self.layout.pairs[k];i,j=PAIRS[k]
        a=frozen(left,(self.layout.roles[i],));b=frozen(right,(self.layout.roles[j],))
        (ha,sa),(hb,sb)=self.maps[k]
        u=np.bincount(ha,weights=sa*a,minlength=w);v=np.bincount(hb,weights=sb*b,minlength=w)
        ui=np.flatnonzero(u);vi=np.flatnonzero(v)
        if self.name=="fft" or (self.name=="auto" and len(ui)*len(vi)>16):
            z=np.fft.irfft(np.fft.rfft(u)*np.fft.rfft(v),n=w)
        else:
            z=np.zeros(w,dtype=np.float64)
            for x in ui:
                z[(x+vi)%w]+=u[x]*v[vi]
        return frozen(z,(w,))


@dataclass(frozen=True,eq=False)
class Page:
    key: str
    zone: int
    revision: int
    payload: np.ndarray
    protected: bool
    event: str
    layout: Layout

    def __post_init__(self):
        if not isinstance(self.key,str) or not self.key or not isinstance(self.event,str) or not self.event:
            raise ValueError("page identities required")
        integer(self.zone);integer(self.revision)
        if type(self.protected) is not bool: raise ValueError("protected must be bool")
        p=frozen(self.payload,(self.layout.width,))
        # Check canonical field integrity before accepting persisted bytes.
        HarmonicCode(self.layout,tuple(p[s] for s in self.layout.slices[:3]))
        object.__setattr__(self,"payload",p)

    @property
    def fingerprint(self):
        return digest(self.payload)

    @property
    def code(self):
        return HarmonicCode(self.layout,tuple(self.payload[s] for s in self.layout.slices[:3]))


@dataclass(frozen=True)
class Event:
    """Authenticated by the native port's actual local frame observer.
    This value type alone is NOT proof that a physical event occurred.
    """
    source: str
    tick: int
    zone: int
    spikes: int
    mesh_tags: int
    energy: float
    local_delivery: bool
    read_record: str = "source"

    def __post_init__(self):
        if not isinstance(self.source,str) or len(self.source)!=64 or any(c not in "0123456789abcdef" for c in self.source):
            raise ValueError("source fingerprint required")
        for v in (self.tick,self.zone,self.spikes,self.mesh_tags):integer(v)
        number(self.energy)
        if type(self.local_delivery) is not bool or not isinstance(self.read_record,str) or not self.read_record:
            raise ValueError("local delivery evidence")
    @property
    def key(self):
        return f"{self.tick}:{self.zone}:{self.source}"


@dataclass(frozen=True,eq=False)
class Activation:
    source: str
    features: np.ndarray
    zones: tuple[int,...]
    weights: tuple[float,...]
    energy: tuple[float,...]
    budget: int
    revision: int
    issuer: object


@dataclass(frozen=True,eq=False)
class Resonance:
    page: Page
    fields: tuple[float,...]
    interactions: tuple[float,...]
    score: float
    weight: float


class NativeKnowledgeCore:
    """Persistent memory + independent ZAP; no hidden answer-specific weights.

    Each page owns width*4 bytes. Acquisition/revision uses a local event,
    CAS revision and monotonic ticks; no destructive eviction. Read-only
    planning never mutates recurrence, memory or learning weights.
    """
    VERSION=1
    def __init__(self,zones,layout=Layout(),capacity=32,seed=339,backend="auto",min_energy=.25):
        self.zones=integer(zones,1);self.layout=layout;self.capacity=integer(capacity,1)
        self.seed=integer(seed);self.operator=CountSketchInteraction(layout,seed,backend)
        self.min_energy=number(min_energy)
        self._pages={};self._last_event_tick=[-1]*zones;self._issuer=object()
        self._weights=np.zeros((zones,70),dtype=np.float32) # h64 + recurrence/chemistry6
        self._bias=np.zeros(zones,dtype=np.float32)
        self._trace=np.zeros(zones,dtype=np.float32)
        self._gain=np.full(zones,.10,dtype=np.float32)
        self.revision=0

    @property
    def pages(self):
        return tuple(self._pages[k] for k in sorted(self._pages))
    @property
    def page_bytes(self):
        return sum(p.payload.nbytes for p in self.pages)
    @property
    def controller_bytes(self):
        return self._weights.nbytes+self._bias.nbytes+self._trace.nbytes+self._gain.nbytes

    def compose(self,code,active=(0,1,2)):
        if code.layout!=self.layout: raise ValueError("layout mismatch")
        active=tuple(active)
        if len(set(active))!=len(active) or any(type(i) is not int or i not in (0,1,2) for i in active):
            raise ValueError("field mask")
        out=np.zeros(self.layout.width,dtype=np.float32);calls=0
        for i in active:out[self.layout.slices[i]]=code.fields[i]
        for k,(i,j) in enumerate(PAIRS):
            if i in active and j in active:
                out[self.layout.slices[k+3]]=self.operator.pair(code.fields[i],code.fields[j],k);calls+=1
        return frozen(out),calls

    def plan(self,code,energy,recurrent,chemistry,budget,*,adaptive=True):
        if code.layout!=self.layout:raise ValueError("layout mismatch")
        energy=tuple(number(x) for x in energy); recurrent=tuple(number(x) for x in recurrent)
        chem=tuple(number(x) for x in chemistry)
        if len(energy)!=self.zones or len(recurrent)!=self.zones or len(chem)!=4:
            raise ValueError("zone/chemistry widths")
        budget=min(self.zones,integer(budget,1))
        h=np.concatenate(code.fields)
        feat=np.array([np.concatenate((h,[recurrent[z],float(self._trace[z]),*chem])) for z in range(self.zones)],dtype=np.float32)
        e=np.asarray(energy)
        raw=np.sum(self._weights*feat,axis=1)+self._bias if adaptive else np.zeros(self.zones)
        # Native ATP/ADO budget is a read-side cap, not a hidden index.
        rank=(.25+.75*e)*(1/(1+np.exp(-np.clip(raw,-8,8))))
        eligible=[z for z in range(self.zones) if energy[z]>=self.min_energy]
        selected=tuple(sorted(eligible,key=lambda z:(-rank[z],z))[:budget])
        return Activation(code.fingerprint,frozen(feat),selected,tuple(float(rank[z]) for z in selected),energy,budget,self.revision,self._issuer)

    def _admit(self,activation,event):
        if not isinstance(activation,Activation) or not isinstance(event,Event):
            raise TypeError("activation and physical observation required")
        z=event.zone
        if (not 0<=z<self.zones or activation.issuer is not self._issuer
                or activation.revision!=self.revision or event.source!=activation.source):
            raise ValueError("stale or foreign event")
        if z not in activation.zones or event.tick<=self._last_event_tick[z]:
            raise ValueError("unselected or replayed event")
        if not event.local_delivery or not event.spikes or not event.mesh_tags or min(event.energy,activation.energy[z])<self.min_energy:
            return False
        return True

    def learn(self,activation,event,*,reward=1.):
        """Bounded local eligibility update, no access to output token IDs."""
        reward=number(reward,-1.,1.)
        if not self._admit(activation,event):return False
        self._feedback(activation,event,reward)
        return True

    def _feedback(self,activation,event,reward):
        z=event.zone;f=activation.features[z];p=1/(1+math.exp(-float(np.clip(self._weights[z]@f+self._bias[z],-8,8))))
        target=(reward+1)*.5
        rate=.035*min(event.energy,activation.energy[z])
        self._weights[z]=np.clip(self._weights[z]+rate*(target-p)*f,-1,1)
        self._bias[z]=np.clip(self._bias[z]+rate*(target-p),-2,2)
        self._trace[z]=.8*self._trace[z]+.2*target
        self._gain[z]=np.clip(self._gain[z]+.02*rate*reward,.02,.20)
        self._last_event_tick[z]=event.tick;self.revision+=1

    def acquire(self,key,code,activation,event,*,expected_revision=None,role=None,protected=False,reward=1.):
        reward=number(reward,-1.,1.)
        if code.layout!=self.layout or activation.source!=code.fingerprint:
            raise ValueError("source/code mismatch")
        if not self._admit(activation,event):return False
        if not isinstance(key,str) or not key or type(protected) is not bool:raise ValueError("page key")
        old=self._pages.get(key)
        if old is None:
            if expected_revision is not None or role is not None or len(self._pages)>=self.capacity:return False
            payload,_=self.compose(code);revision=0
        else:
            if old.protected or old.zone!=event.zone or expected_revision!=old.revision or role not in ROLES:return False
            i=ROLES.index(role)
            if any(not np.array_equal(a,b) for k,(a,b) in enumerate(zip(old.code.fields,code.fields)) if k!=i):
                raise ValueError("revision changed unrelated role")
            payload=old.payload.copy();payload[self.layout.slices[i]]=code.fields[i]
            for k,(a,b) in enumerate(PAIRS):
                if i in (a,b):payload[self.layout.slices[k+3]]=self.operator.pair(code.fields[a],code.fields[b],k)
            revision=old.revision+1
        page=Page(key,event.zone,revision,payload,protected,event.key,self.layout)
        self._pages[key]=page
        self._feedback(activation,event,reward)
        return True

    def recall(self,code,activation,*,limit=2,threshold=.2,active=(0,1,2)):
        if (activation.issuer is not self._issuer or activation.source!=code.fingerprint
                or activation.revision!=self.revision):raise ValueError("stale activation")
        active=tuple(active)
        if not activation.zones:return (),0
        q,calls=self.compose(code,active)
        return self._recall_composed(code,activation,q,active,limit,threshold),calls

    def _recall_composed(self,code,activation,q,active,limit,threshold):
        threshold=number(threshold,-1,1)
        candidates=[]
        weights=dict(zip(activation.zones,activation.weights))
        for p in self.pages:
            if p.zone not in weights:continue
            def cos(i):
                s=self.layout.slices[i];a=q[s];b=p.payload[s]
                n=float(np.linalg.norm(a)*np.linalg.norm(b))
                return float(np.clip(np.dot(a,b)/n,-1,1)) if n>1e-12 else 0.
            fields=tuple(cos(i) for i in range(3));pairs=tuple(cos(i+3) for i in range(3))
            coords=[fields[i] for i in active]+[pairs[k] for k,(i,j) in enumerate(PAIRS) if i in active and j in active]
            score=sum(coords)/len(coords) if coords else -1.
            if score>=threshold:candidates.append(Resonance(p,fields,pairs,score,weights[p.zone]))
        return tuple(sorted(candidates,key=lambda r:(-r.score*r.weight,r.page.key))[:integer(limit,1)])

    def gain(self,z):return float(self._gain[z])

    def state(self):
        """Explicit versioned data-only checkpoint, independent of Flat W."""
        return dict(version=self.VERSION,zones=self.zones,roles=list(self.layout.roles),width=self.layout.width,
                    capacity=self.capacity,seed=self.seed,backend=self.operator.name,min_energy=self.min_energy,
                    revision=self.revision,last_event_tick=list(self._last_event_tick),
                    weights=self._weights.tolist(),bias=self._bias.tolist(),trace=self._trace.tolist(),gain=self._gain.tolist(),
                    pages=[dict(key=p.key,zone=p.zone,revision=p.revision,payload=p.payload.tolist(),protected=p.protected,event=p.event,
                                sha=p.fingerprint) for p in self.pages])

    def fingerprint(self):return sha256(json.dumps(self.state(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_state(cls,state):
        if state["version"]!=cls.VERSION:raise ValueError("checkpoint version")
        obj=cls(state["zones"],Layout(tuple(state["roles"]),state["width"]),state["capacity"],state["seed"],state["backend"],state["min_energy"])
        for attr,k,shape,lo,hi in (("_weights","weights",(obj.zones,70),-1,1),("_bias","bias",(obj.zones,),-2,2),
                                  ("_trace","trace",(obj.zones,),0,1),("_gain","gain",(obj.zones,),.02-1e-7,.20+1e-7)):
            a=frozen(state[k],shape)
            if a.min()<lo or a.max()>hi:raise ValueError("controller range")
            setattr(obj,attr,a.copy())
        obj.revision=integer(state["revision"])
        ticks=state["last_event_tick"]
        if len(ticks)!=obj.zones or any(type(t) is not int or t< -1 for t in ticks):raise ValueError("event clocks")
        obj._last_event_tick=list(ticks)
        for r in state["pages"]:
            p=Page(r["key"],r["zone"],r["revision"],r["payload"],r["protected"],r["event"],obj.layout)
            if p.zone>=obj.zones or p.key in obj._pages or p.fingerprint!=r["sha"]:raise ValueError("invalid page receipt")
            # Verify interactions from canonical h, including operator parity.
            reconstructed,_=obj.compose(p.code)
            if not np.allclose(p.payload,reconstructed,rtol=0,atol=2e-6):raise ValueError("invalid interaction")
            obj._pages[p.key]=p
        if len(obj._pages)>obj.capacity:raise ValueError("capacity")
        return obj
