"""Exact observed source addressing, separate from semantic/fact/response authority."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
def pin(x):
 if type(x)is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("invalid digest")
 return x
def digest(x):return sha256(json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def row_pin(x):
 v=np.asarray(x,dtype="<f4")
 if v.shape!=(64,) or not np.isfinite(v).all():raise ValueError("invalid actual CA3 row")
 return sha256(v.tobytes()).hexdigest()
@dataclass(frozen=True,slots=True)
class Registration:
 source_sha:str
 source_plan:str
 encoder_sha:str
 namespace:str
 row:int
 row_sha:str
 query_sha:str
 def __post_init__(self):
  for x in (self.source_sha,self.source_plan,self.encoder_sha,self.namespace,self.row_sha,self.query_sha):pin(x)
  if type(self.row)is not int or self.row<0:raise ValueError("invalid row address")
@dataclass(frozen=True,slots=True)
class Directory:
 entries:tuple[Registration,...]=()
 @property
 def sha(self):return digest([[r.source_sha,r.source_plan,r.encoder_sha,r.namespace,r.row,r.row_sha,r.query_sha]for r in self.entries])
 def register(self,r,*,expected,actual_row,namespace):
  if self.sha!=pin(expected) or type(r)is not Registration or r.namespace!=pin(namespace) or row_pin(actual_row)!=r.row_sha:raise ValueError("foreign registration or row")
  # Identical replay idempotent. Conflicting same source or shared row retain
  # all receipts; resolution refuses ambiguous addresses rather than choosing.
  out=tuple(sorted(set(self.entries+(r,)),key=lambda x:(x.namespace,x.source_sha,x.row,x.row_sha,x.source_plan,x.encoder_sha,x.query_sha)))
  return Directory(out)
 def resolve(self,*,source_sha,source_plan,encoder_sha,namespace,expected,actual_rows):
  for x in (source_sha,source_plan,encoder_sha,namespace,expected):pin(x)
  if self.sha!=expected:return dict(status="stale_directory",row=None,fact_authority=False)
  rs=[r for r in self.entries if (r.source_sha,r.source_plan,r.encoder_sha,r.namespace)==(source_sha,source_plan,encoder_sha,namespace)]
  if len(rs)!=1:return dict(status="unobserved_or_ambiguous_source",row=None,fact_authority=False)
  r=rs[0];same=[q for q in self.entries if q.namespace==namespace and q.row==r.row]
  if len({q.source_sha for q in same})!=1:return dict(status="shared_row_unresolved",row=None,fact_authority=False)
  if r.row>=len(actual_rows) or row_pin(actual_rows[r.row])!=r.row_sha:return dict(status="stale_actual_row",row=None,fact_authority=False)
  return dict(status="observed_address",row=r.row,row_sha=r.row_sha,query_sha=r.query_sha,fact_authority=False)
