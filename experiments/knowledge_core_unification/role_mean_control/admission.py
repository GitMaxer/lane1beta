"""Prospective ridge admission only; UKC01 historical path unchanged.
Fixed +0.01 cosine gain on every known anchor's independent calibration mean,
with at least two globally disjoint calibration contexts per anchor. No test
rows enter fit/admission; no role or execution authority conferred.
"""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from native_role_bridge import Calibration,Observation,unit,direction_sha,require,DNATIVE,VERIFY_COS
MIN_GAIN=.01

def _frozen(x):
 a=np.ascontiguousarray(x,dtype=np.float64);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
@dataclass(frozen=True,eq=False)
class RidgeAdmission:
 candidate:Calibration
 means:MappingProxyType
 evidence:MappingProxyType
 fit_contexts:frozenset
 calibration_contexts:frozenset
 source_events:frozenset
 observation_ids:frozenset
 admitted:bool
 @classmethod
 def fit(cls,train,calibration,*,scope):
  train=tuple(train);calibration=tuple(calibration);obs=train+calibration
  require(all(isinstance(o,Observation)for o in obs),'typed observed evidence')
  ft=frozenset(o.context_id for o in train);ct=frozenset(o.context_id for o in calibration);require(not ft&ct,'global fit/calibration context overlap')
  anchors={o.anchor_id for o in train};require(anchors and {o.anchor_id for o in calibration}==anchors,'calibration anchor support')
  require(all(len({o.context_id for o in calibration if o.anchor_id==a})>=2 for a in anchors),'insufficient independent calibration contexts')
  ridge=Calibration.fit(train,calibration,scope=scope);means={};evidence={}
  for a in sorted(anchors):
   t=[o for o in train if o.anchor_id==a];c=[o for o in calibration if o.anchor_id==a];m=_frozen(unit(np.mean([unit(o.prepared,DNATIVE)for o in t],axis=0),DNATIVE));means[a]=m
   # Existing ridge candidate supplies exact paired calibration cosine receipts.
   rc=tuple(float(v)for v in ridge.eligible[a]);mc=tuple(float(m@unit(o.prepared,DNATIVE))for o in c);gain=float(np.mean(rc)-np.mean(mc))if rc else float('-inf');ok=bool(rc and len(rc)==len(mc)and min(rc)>=VERIFY_COS and gain>=MIN_GAIN)
   evidence[a]=MappingProxyType(dict(ridge=rc,mean=mc,gain=gain if np.isfinite(gain)else None,admitted=ok))
  return cls(ridge,MappingProxyType(means),MappingProxyType(evidence),ft,ct,frozenset((o.source_id,o.revision,o.context_id)for o in obs),frozenset(o.observation_id for o in obs),all(v['admitted']for v in evidence.values()))
 def qualified_map(self,*,owner_sha,runtime_sha,scope):
  require((owner_sha,runtime_sha,scope)==(self.candidate.owner_sha256,self.candidate.runtime_sha256,self.candidate.scope),'stale owner/runtime/scope')
  require(self.admitted and bool(self.evidence) and all(v['admitted'] and v['gain'] is not None and v['gain']>=MIN_GAIN for v in self.evidence.values()),'ridge not independently superior to train-only mean')
  # Historical plan still separately requires fresh occurrence receipt and expression authority.
  return self.candidate
 def evaluate_external(self,test):
  """Independent diagnostic, never fit/admission mutation. No output authority."""
  test=tuple(test);require(test and all(isinstance(o,Observation)for o in test),'typed independent test evidence');contexts={o.context_id for o in test};require(not contexts&(self.fit_contexts|self.calibration_contexts),'global external test context overlap');require(len({o.observation_id for o in test})==len(test)and not self.observation_ids&{o.observation_id for o in test}and not self.source_events&{(o.source_id,o.revision,o.context_id)for o in test},'external source replay')
  rows=[]
  for o in test:
   require(o.anchor_id in self.means and direction_sha(o.direction)==self.candidate.anchor_directions[o.anchor_id],'unpaired external anchor');require((o.owner_sha256,o.runtime_sha256,o.origin)==(self.candidate.owner_sha256,self.candidate.runtime_sha256,self.candidate.scope),'stale external evidence');target=unit(o.prepared,DNATIVE);m=float(self.means[o.anchor_id]@target)
   try:r=float(self.candidate.project(o.anchor_id,o.direction,o.owner_sha256,o.runtime_sha256,o.origin)@target)
   except ValueError:r=None
   rows.append(dict(anchor=o.anchor_id,context=o.context_id,ridge_cos=r,mean_cos=m,calibration_admitted=self.admitted,execution_permitted=False))
  return tuple(rows)
