"""M281 independent actor calibration of inferred temporal forecast regions.
Separate FIT/TUNE model receipts and one calibration sequence per independent
actor. Group-level maximum RMS error over 3 forecast steps. Finite-sample
order statistic; if requested coverage cannot be supported, radius is None.
This is an empirical split conformal candidate under exchangeability, not
an assertion that the real KIT actor groups are exchangeable or a fact.
"""
from dataclasses import dataclass
from hashlib import sha256
import math,numpy as np
from .temporal_forecast_lease import TemporalForecastLease,ForecastFrame
from .derived_experience_field import signed,design
from .prepared_experience_chart import frozen
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,require

CAL_PREDICATES=('calibration-next','calibration-two','calibration-three')

@dataclass(frozen=True)
class InferredForecastRegion:
    forecast:ForecastFrame
    target_coverage:float
    rms_radius:float|None
    calibration_groups:int
    calibration_pin:str
    execution_permitted:bool=False
    evidence_kind:str='inferred'

class TemporalUncertaintyLease:
    def __init__(self,core,temporal,receipts,*,expected_generation,novelty_scaling=False):
        require(type(novelty_scaling)is bool,'explicit calibration scaling mode')
        require(type(core)is ExperienceCore and type(temporal)is TemporalForecastLease and temporal._core is core and temporal._snapshot is core.snapshot() and temporal._generation==expected_generation and core.digest()==expected_generation,'current temporal source lease')
        require(type(receipts)is tuple and 6<=len(receipts)<=8192 and all(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)) for r in receipts),'bounded typed calibration receipts')
        snapshot=core.snapshot();_,body=core.views();model=temporal._model;source_groups=set();grouped={};seen=set();fit_priors={};tune_priors={}
        for r in model._receipts:
            a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale model receipt');o=a[1];source_groups.add(o.group)
            (fit_priors if o.partition=='fit' else tune_priors).setdefault(o.group,[]).append(signed(o.before))
        for r in sorted(receipts):
            a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale calibration witness');o=a[1]
            require(r[0] not in seen and o.group not in source_groups and o.scope==model._scope[0] and o.context==model._scope[1] and o.predicate in CAL_PREDICATES and o.present and o.partition=='validate','independent scoped calibration required')
            seen.add(r[0]);row=grouped.setdefault(o.group,{});require(o.predicate not in row,'one calibration sequence per actor');row[o.predicate]=(signed(o.before),signed(o.after))
        self._novelty=novelty_scaling;self._fit=tuple(frozen(np.stack(v)) for _,v in sorted(fit_priors.items())) if novelty_scaling else ();self._reference=1.
        if novelty_scaling:
            require(len(self._fit)>=4 and len(tune_priors)>=2,'independent prior support for calibration scaling')
            ref=[float(np.median([self._distance(q) for q in rows])) for rows in tune_priors.values()];self._reference=max(float(np.median(ref)),1e-8)
        scores=[]
        for group,row in sorted(grouped.items()):
            require(set(row)==set(CAL_PREDICATES),'complete three-horizon calibration sequence');q=row[CAL_PREDICATES[0]][0];require(all(np.array_equal(q,row[k][0]) for k in CAL_PREDICATES),'calibration prior mismatch')
            f=temporal.read(core,q,expected_generation=expected_generation,horizon=3);scores.append(max(float(np.sqrt(np.mean((s.state-row[k][1])**2))) for s,k in zip(f.steps,CAL_PREDICATES))/self._scale(q))
        require(len(scores)>=2 and core.snapshot() is snapshot and core.digest()==expected_generation,'insufficient or changed calibration')
        self._core=core;self._temporal=temporal;self._snapshot=snapshot;self._generation=expected_generation;self._scores=tuple(sorted(scores));self._receipts=tuple(sorted(receipts));spec=['source-temporal-rms-conformal-v1',model.model_pin,self._receipts,list(self._scores)]
        if novelty_scaling:spec=['source-temporal-novelty-normalized-v1',model.model_pin,self._receipts,self._reference,list(self._scores)]
        self.calibration_pin=sha256(encode(spec)).hexdigest()
    def _distance(self,q):
        d=sorted(float(np.sqrt(np.mean((rows-q)**2,axis=1)).min()) for rows in self._fit);return float(np.median(d[:3]))
    def _scale(self,q):
        return float(np.clip(self._distance(q)/self._reference,.5,2.)) if self._novelty else 1.
    def read(self,core,prior,*,expected_generation,target_coverage=.9):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale calibration lease')
        require(type(target_coverage) in (float,int) and not isinstance(target_coverage,bool) and math.isfinite(target_coverage) and 0<target_coverage<1,'explicit coverage level')
        q=np.asarray(prior,dtype=np.float64);require(q.ndim==1,'one bounded physical prior');design(q);n=len(self._scores);k=math.ceil((n+1)*float(target_coverage));radius=self._scores[k-1]*self._scale(q) if k<=n else None
        f=self._temporal.read(core,prior,expected_generation=expected_generation,horizon=3);require(core.snapshot() is self._snapshot,'publication during forecast region');return InferredForecastRegion(f,float(target_coverage),radius,n,self.calibration_pin)
