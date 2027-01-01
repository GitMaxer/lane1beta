"""Proposed caller-local ephemeral live fence; not a global receipt type.
Must be created only inside independently replayed actual carrier callback.
No archive conversion or serialization. Existing generic typed bridge remains
legacy receipt checker, not a native owner/clock authority service.
"""
from hashlib import sha256
from copy import deepcopy
from dataclasses import dataclass
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation
from experiments.knowledge_core_unification.yellow.y485.online import digest

def require(ok,msg):
 if not ok:raise ValueError(msg)

def actual_pins(core,q,m,rec):
 p=q.validate(m);require(type(rec) is OnlineSupportObservation,'explicit current online observation type required')
 return dict(owner=state_hash(core),rng=rng_pin(),clock=list(clocks(core)),weight=learned(core),source_pin=p.source_pin,h_sha=p.h_sha,h_payload_sha=sha256(p.payload).hexdigest(),source_owner=q.owner,generation=q.generation,epoch=q.epoch,address_sha=digest(q.address),receipt_sha=rec.native_sha,receipt_source=rec.source_pin,receipt_field=rec.field_sha,receipt_generation=rec.generation,receipt_plan=rec.plan_sha,receipt_status=rec.status,receipt_values_sha=sha256(rec.values).hexdigest() if rec.values is not None else None)

class LiveFence:
 """Private callback capability; expire after actual live carrier scope exits."""
 def __init__(self,current,physical):
  # This is intentionally caller-local, not unforgeable global authority.
  self._pins=deepcopy(current);self._open=True
  require(all(current[k]==physical[k] for k in ('owner','rng','clock','weight','source_pin','h_sha')),'live physical fence differs from actual current capture')
  require(current['receipt_status']=='qualified_online_support' and current['receipt_values_sha'] is not None,'qualified observation with measured bytes required')
  require(current['source_pin']==current['receipt_source'] and current['h_sha']==current['receipt_field'] and current['generation']==current['receipt_generation'],'current typed source/receipt mismatch')
 def verify_pins(self,current):
  require(self._open,'live callback expired')
  require(current==self._pins,'live actual owner/RNG/clock/weight/source/receipt fence mismatch')
  return True
 def verify(self,core,q,m,rec):return self.verify_pins(actual_pins(core,q,m,rec))
 def close(self):self._open=False

def capture(core,q,m,rec,physical):
 """Call ONLY after actual raw replay, inside carrier callback."""
 now=actual_pins(core,q,m,rec);return LiveFence(now,physical)
