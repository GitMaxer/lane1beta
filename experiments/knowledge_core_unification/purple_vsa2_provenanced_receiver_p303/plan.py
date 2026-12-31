"""Integrity-bound local physiology plan; evidence is supplied by a separate observed owner."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import SourcePlan,verify
STATES=("observed_in_scope","absent","conflict","hypothesis","out_of_scope")
def digest(x):return sha256(json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def pin(x):
 if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("invalid digest")
 return x
def matrix_bytes(a,shape):
 a=np.asarray(a,dtype="<f8")
 if a.shape!=shape or not np.isfinite(a).all():raise ValueError("invalid dimensions or finite range")
 return a.tobytes()
def view_hash(v):return sha256(matrix_bytes(v,(64,))).hexdigest()
@dataclass(frozen=True,slots=True)
class Evidence:
 source_sha:str
 span_plan_sha:str
 owner_sha:str
 scope:str
 statuses:tuple[str,str]
 spans:tuple[tuple[int,...],tuple[int,...]]
 @property
 def sha(self):return digest([self.source_sha,self.span_plan_sha,self.owner_sha,self.scope,self.statuses,self.spans])
@dataclass(frozen=True,slots=True)
class Access:
 owner_sha:str
 source_operator_sha:str
 receiver_calibration_sha:str
 runtime_sha:str
 theta:bytes
 mean:bytes
 drive:bytes
 cells:tuple[int,int]
 offsets:bytes
 @property
 def sha(self):
  return digest([self.owner_sha,self.source_operator_sha,self.receiver_calibration_sha,self.runtime_sha,self.theta.hex(),self.mean.hex(),self.drive.hex(),self.cells,self.offsets.hex()])
def compile_access(*,owner_sha,source_operator_sha,receiver_calibration_sha,runtime_sha,theta,mean,drive,cells,offsets):
 for x in (owner_sha,source_operator_sha,receiver_calibration_sha,runtime_sha):pin(x)
 if not isinstance(cells,(list,tuple)) or len(cells)!=2 or len(set(cells))!=2 or any(type(c) is not int or not 0<=c<128 for c in cells):raise ValueError("invalid cell address")
 t=matrix_bytes(theta,(64,2));m=matrix_bytes(mean,(64,));d=matrix_bytes(drive,(4,2));o=matrix_bytes(offsets,(2,))
 if np.max(np.abs(np.frombuffer(o,dtype="<f8")))>.25 or np.max(np.linalg.norm(np.frombuffer(d,dtype="<f8").reshape(4,2),axis=0))>.150001:raise ValueError("out of bounded calibration")
 return Access(owner_sha,source_operator_sha,receiver_calibration_sha,runtime_sha,t,m,d,tuple(cells),o)
def apply(access,source,evidence,vector,*,expected_access,expected_source,expected_evidence,expected_evidence_owner,expected_receiver_owner,expected_operator,expected_runtime,expected_calibration,expected_scope,expected_vector,tokenizer_pin,text,ids,split,encode,stop=()):
 # Independent current receipts are required; content digests are not authority.
 if type(access) is not Access or type(source) is not SourcePlan or type(evidence) is not Evidence:raise ValueError("untyped request")
 if access.sha!=pin(expected_access) or evidence.sha!=pin(expected_evidence) or evidence.owner_sha!=pin(expected_evidence_owner) or access.owner_sha!=pin(expected_receiver_owner) or access.source_operator_sha!=pin(expected_operator) or access.runtime_sha!=pin(expected_runtime) or access.receiver_calibration_sha!=pin(expected_calibration):raise ValueError("stale calibration/evidence owner")
 if evidence.source_sha!=pin(expected_source) or source.input_digest!=expected_source or evidence.span_plan_sha!=source.digest or evidence.scope!=expected_scope:raise ValueError("foreign source or scope")
 if not verify(source,text,tokenizer_pin,split,encode,ids,stop):raise ValueError("invalid source BPE plan")
 if view_hash(vector)!=pin(expected_vector):raise ValueError("stale source vector")
 if type(evidence.statuses) is not tuple or len(evidence.statuses)!=2 or type(evidence.spans) is not tuple or len(evidence.spans)!=2:raise ValueError("missing axes")
 use=[]
 for status,spans in zip(evidence.statuses,evidence.spans):
  if status not in STATES or type(spans) is not tuple or any(type(i) is not int or not 0<=i<len(source.spans) or not source.spans[i].lexical for i in spans) or len(set(spans))!=len(spans):raise ValueError("invalid typed occurrence")
  if status=="observed_in_scope" and not spans:raise ValueError("missing observed span")
  use.append(status=="observed_in_scope")
 if set(evidence.spans[0])&set(evidence.spans[1]):raise ValueError("ambiguous multi-axis evidence occurrence")
 x=np.asarray(vector,dtype=float);T=np.frombuffer(access.theta,dtype="<f8").reshape(64,2);mu=np.frombuffer(access.mean,dtype="<f8");D=np.frombuffer(access.drive,dtype="<f8").reshape(4,2);off=np.frombuffer(access.offsets,dtype="<f8");z=np.clip((x-mu)@T,-1,1);u=np.where(use,z,0.);gain=D@u
 gain=np.where(np.tile(use,2),gain,0.)
 gain=gain/max(1.,float(np.max(np.abs(gain)))/.15)
 # An unobserved axis must not receive a constant threshold shift either.
 offsets=np.where(use,off,0.)
 return dict(raw_coordinate=z.tolist(),qualified_coordinate=u.tolist(),gains=gain.tolist(),offsets=offsets.tolist(),cells=access.cells,qualified=tuple(use),fact_authority=False,execution_permitted=False)
