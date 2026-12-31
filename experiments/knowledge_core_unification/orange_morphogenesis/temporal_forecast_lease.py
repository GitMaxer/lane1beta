"""M280: bounded source-current inferred composition of equal-window M.
Each forecast step remains an inferred numerical state, never an observed
HKB witness or execution permission. Exact current owner binding, explicit
model and input/output digest chain, bounded steps, deterministic replay.
No sidecar factual authority or automatic writes.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .grouped_derived_field import GroupedDerivedField
from .derived_experience_field import design
from .prepared_experience_chart import frozen
from ..global_merge.experience_core import ExperienceCore
from ..hkb.contract import encode,require

@dataclass(frozen=True)
class InferredStep:
    index:int
    state:np.ndarray
    input_sha256:str
    output_sha256:str
    chain_sha256:str
    kind:str='inferred'

@dataclass(frozen=True)
class ForecastFrame:
    generation:str
    model_pin:str
    query_sha256:str
    steps:tuple
    execution_permitted:bool=False
    evidence_kind:str='inferred'

class TemporalForecastLease:
    def __init__(self,core,model,*,expected_generation):
        require(type(core)is ExperienceCore and type(model)is GroupedDerivedField and model._core is core and model._snapshot is core.snapshot() and model._generation==expected_generation and core.digest()==expected_generation,'current grouped source model required')
        require(model._scope[1]=='equal-duration-075s-window-v1' and model._scope[2]=='next-window','one-step equal-duration temporal contract required')
        self._core=core;self._model=model;self._snapshot=core.snapshot();self._generation=expected_generation
    @staticmethod
    def _sha(x):return sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
    def _read_current(self,core,q,horizon):
        # Per-step model predict retains exact owner/snapshot checks and uses
        # the same single-vector arithmetic path as scalar read.
        origin=self._sha(q);chain=sha256(encode(['inferred-temporal-v1',self._generation,self._model.model_pin,origin])).hexdigest();steps=[]
        for j in range(1,horizon+1):
            v=self._model.predict(core,q,expected_generation=self._generation);a,b=self._sha(q),self._sha(v);chain=sha256(encode([chain,j,a,b])).hexdigest();steps.append(InferredStep(j,frozen(v),a,b,chain));q=v
        return ForecastFrame(self._generation,self._model.model_pin,origin,tuple(steps))
    def _admit(self,core,expected_generation,horizon,check_digest=False):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation and (not check_digest or core.digest()==expected_generation),'stale or foreign temporal lease');require(type(horizon)is int and 1<=horizon<=8,'bounded temporal horizon')
    def read(self,core,prior,*,expected_generation,horizon):
        self._admit(core,expected_generation,horizon);q=np.asarray(prior,dtype=np.float64);require(q.ndim==1,'one bounded physical prior');design(q)
        f=self._read_current(core,q,horizon);require(core.snapshot() is self._snapshot and core.digest()==expected_generation,'publication during forecast');return f
    def read_many(self,core,priors,*,expected_generation,horizon):
        # One owner digest at each edge, every row/step still checks immutable
        # snapshot identity. No GEMM reordering/FP behavior change per row.
        self._admit(core,expected_generation,horizon,True);q=np.asarray(priors,dtype=np.float64);require(q.ndim==2 and 1<=len(q)<=8192 and len(q)*horizon<=16384,'bounded forecast batch');design(q)
        out=tuple(self._read_current(core,row,horizon) for row in q);require(core.snapshot() is self._snapshot and core.digest()==expected_generation,'publication during forecast batch');return out
    def verify(self,core,prior,frame,*,expected_generation):
        require(type(frame)is ForecastFrame and frame.execution_permitted is False and frame.evidence_kind=='inferred','inferred forecast frame required')
        fresh=self.read(core,prior,expected_generation=expected_generation,horizon=len(frame.steps));require((frame.generation,frame.model_pin,frame.query_sha256)==(fresh.generation,fresh.model_pin,fresh.query_sha256),'forecast frame provenance mismatch')
        for a,b in zip(frame.steps,fresh.steps):
            require(type(a)is InferredStep and a.kind=='inferred' and (a.index,a.input_sha256,a.output_sha256,a.chain_sha256)==(b.index,b.input_sha256,b.output_sha256,b.chain_sha256) and np.array_equal(a.state,b.state),'forecast step mismatch')
        return True
