"""Deterministic prospective geometry derived from current HKB packets alone.
One existing ExperienceCore is the authority; the inferred numeric field is
not a fact, capability or new owner. A prepared candidate is invalid after
any owner publication; explicit reconstruction uses only active receipts.
Supports an opt-in dense signed triadic sensor schema (47 named coordinates).
No externally supplied training vectors, weights or model pins are trusted.
"""
from hashlib import sha256
import numpy as np
from ..hkb.body import _receipt
from ..hkb.contract import LABELS,encode,require,name
from ..global_merge.experience_core import ExperienceCore
from .prepared_experience_chart import frozen

WIDTH=47

def signed(field):
    require(tuple(i for i,_ in field)==tuple(range(WIDTH)), 'complete signed sensor observation required')
    z=np.asarray([w[2]-w[0] for _,w in field],dtype=np.float64)
    require(np.isfinite(z).all() and np.max(np.abs(z))<=1, 'bounded signed observation')
    return z

def design(x):
    x=np.asarray(x,dtype=np.float64)
    require(x.ndim in (1,2) and x.shape[-1]==WIDTH and np.isfinite(x).all() and np.max(np.abs(x),initial=0)<=1,'bounded signed query')
    return np.concatenate((np.ones(x.shape[:-1]+(1,)),x),axis=-1)

class DerivedExperienceField:
    """Reproducible, source-bound candidate with CAL-selected rank and ridge."""
    def __init__(self,core,receipts,*,expected_generation,scope,context,predicate):
        require(type(core)is ExperienceCore and type(expected_generation)is str and core.digest()==expected_generation,'current authority required')
        name(scope);name(context);name(predicate)
        require(type(receipts)is tuple and 6<=len(receipts)<=8192,'bounded explicit receipts')
        require(all(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)) for r in receipts),'typed receipt')
        snapshot=core.snapshot();_,body=core.views();rows={'fit':[],'validate':[]};groups=set();seen=set()
        for r in sorted(receipts):
            require(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)), 'typed receipt')
            active=body._active.get(r[0]);require(active is not None and _receipt(active[0])==r and body._atlas.current(body._owner,active[0]),'stale source receipt')
            _,o=active
            require(r[0] not in seen and o.group not in groups,'one independent source group per vote')
            require(o.scope==scope and o.context==context and o.predicate==predicate and o.present and o.partition in rows,'wrong observation scope')
            seen.add(r[0]);groups.add(o.group);rows[o.partition].append((signed(o.before),signed(o.after)))
        require(len(rows['fit'])>=4 and len(rows['validate'])>=2,'insufficient independent FIT/CAL groups')
        X,Y=(np.stack(v) for v in zip(*rows['fit']));C,T=(np.stack(v) for v in zip(*rows['validate']))
        A=design(X);B=design(C)
        # Fit residual relative to same measured prior, not supplied hidden future.
        residual=Y-X;_,_,V=np.linalg.svd(residual,full_matrices=False)
        options=[]
        for lam in (.1,1.,10.,100.):
            W=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@residual)
            for k in (0,4,8,14,WIDTH):
                k=min(k,len(V)); Z=V[:k].T;w=(W@Z)@Z.T
                loss=float(np.mean((np.clip(C+B@w,-1,1)-T)**2));options.append((loss,k,lam,w))
        loss,k,lam,W=min(options,key=lambda o:(o[0],o[1],o[2]));require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during derivation')
        self._core=core;self._snapshot=snapshot;self._generation=expected_generation;self._W=frozen(W)
        self._receipts=tuple(sorted(receipts));self._scope=(scope,context,predicate)
        self.rank=k;self.ridge=lam;self.cal_loss=loss;self.fit_count=len(X);self.cal_count=len(C)
        self.model_pin=sha256(encode(['source-derived-signed47-v1',scope,context,predicate,sorted(receipts),k,lam])+np.asarray(W,dtype='<f8').tobytes()).hexdigest()
        # Independent actor CAL-only scalar gate on the physical correction.
        # Keep the original model and its identity unchanged; calibrated use
        # is a separate optional inferred view, never a factual admission.
        delta=B@W;options=[(float(np.mean((np.clip(C+a*delta,-1,1)-T)**2)),a) for a in (0.,.25,.5,.75,1.)]
        self.calibrated_loss,self.calibrated_gain=min(options,key=lambda z:(z[0],z[1]));self.calibrated_pin=sha256(encode(['source-derived-signed47-gain-v1',self.model_pin,self.calibrated_gain])).hexdigest()
    def predict(self,core,x,*,expected_generation):
        require(self._core is not None and core is self._core and expected_generation==self._generation and core.snapshot() is self._snapshot,'stale or foreign derived field')
        A=design(x);y=np.clip(np.asarray(x,dtype=np.float64)+A@self._W,-1,1)
        require(core.snapshot() is self._snapshot,'owner publication during prediction');return y
    def predict_calibrated(self,core,x,*,expected_generation):
        require(self._core is not None and core is self._core and expected_generation==self._generation and core.snapshot() is self._snapshot,'stale or foreign derived field')
        A=design(x);y=np.clip(np.asarray(x,dtype=np.float64)+self.calibrated_gain*(A@self._W),-1,1)
        require(core.snapshot() is self._snapshot,'owner publication during prediction');return y
    def close(self):
        self._core=None;self._snapshot=None;self._W=None
