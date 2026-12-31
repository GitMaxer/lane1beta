"""M268: source-current, bounded magnitude policy for inferred rich fields.
The model supplies only its predicted correction; actual source FIT packets
supply the scale. Same owner/generation, no direct output or fact API.
Group-weighted quantile prevents duplicate-window mass inflation. Prepared
single-writer detached lease, not native runtime or execution admission.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .derived_experience_field import DerivedExperienceField,signed,design
from .grouped_derived_field import GroupedDerivedField
from .prepared_experience_chart import frozen
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,require

@dataclass(frozen=True)
class MagnitudeFrame:
    direction: np.ndarray
    gain: float
    norm: float
    absent: bool
    model_pin: str
    generation: str
    policy_pin: str

class SourceMagnitudePolicy:
    def __init__(self,core,model,*,expected_generation,cap=2.,quantile=.9):
        require(type(core)is ExperienceCore and type(model) in (DerivedExperienceField,GroupedDerivedField) and model._core is core and model._snapshot is core.snapshot() and model._generation==expected_generation and core.digest()==expected_generation,'current process-owned source model required')
        require(type(cap) in (float,int) and not isinstance(cap,bool) and np.isfinite(cap) and 0<cap<=2 and type(quantile) in (float,int) and np.isfinite(quantile) and .5<=quantile<=1,'bounded magnitude policy')
        snapshot=core.snapshot();_,body=core.views();norms=[];groups=[]
        for r in model._receipts:
            a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale model dependency')
            o=a[1];require((o.scope,o.context,o.predicate)==model._scope,'wrong source scope')
            if o.partition=='fit':norms.append(float(np.linalg.norm(signed(o.after)-signed(o.before))));groups.append(o.group)
        n=np.asarray(norms);_,rev,count=np.unique(groups,return_inverse=True,return_counts=True);require(len(count)>=4,'independent FIT support');w=1./count[rev];ix=np.argsort(n,kind='stable');c=np.cumsum(w[ix]);j=min(int(np.searchsorted(c,float(quantile)*c[-1],side='left')),len(n)-1);bound=max(float(n[ix[j]]),1e-8)
        require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during scale derivation')
        self._core=core;self._model=model;self._snapshot=snapshot;self._generation=expected_generation;self.bound=bound;self.cap=float(cap);self.quantile=float(quantile);self.fit_groups=len(count);self.fit_rows=len(n)
        self.policy_pin=sha256(encode(['source-magnitude-policy-v1',model.model_pin,bound,self.cap,self.quantile])).hexdigest()
    def read(self,core,prior,*,expected_generation):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale or foreign magnitude source')
        q=np.asarray(prior,dtype=np.float64);require(q.ndim==1,'one bounded physical prior');design(q)
        z=self._model.predict(core,q,expected_generation=expected_generation)-q;n=float(np.linalg.norm(z));absent=n<=1e-12;direction=frozen(np.zeros_like(z) if absent else z/n);gain=0. if absent else self.cap*min(n/self.bound,1.)
        require(core.snapshot() is self._snapshot,'publication during magnitude read');return MagnitudeFrame(direction,gain,n,absent,self._model.model_pin,self._generation,self.policy_pin)
