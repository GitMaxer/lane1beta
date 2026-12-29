"""Detached immutable source-scoped pole admission; never writes native bank.
Current UKC declared source evidence, no token targets or authentication claim.
"""
from dataclasses import dataclass
import numpy as np
THRESHOLD=.985;BOUNDARY=1e-6;MAX_CAP=4096

def vector(q):
 a=np.asarray(q)
 if a.dtype!=np.float32 or a.shape!=(64,)or not np.isfinite(a).all():raise ValueError('typed finite FP32 pole')
 n=float(np.linalg.norm(a.astype(np.float64)))
 if not .99999<=n<=1.00001:raise ValueError('unit pole')
 return np.frombuffer(np.ascontiguousarray(a).tobytes(),dtype=np.float32)
def sim(a,b):
 x=a.astype(np.float64);y=b.astype(np.float64);return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
def proof_set(answer):return frozenset((o,tuple(r))for o,refs in answer.proof for r in refs)
def binding(core,scope,cues,role):
 try:a=core.query(scope,cues,role)
 except (ValueError,TypeError,KeyError):return None,'invalid_request'
 if a.status!='observed' or not a.identity or not a.proof or a.execution_permitted:return None,a.status
 key=(scope,role,a.identity,tuple(sorted((c.role,c.identity)for c in cues)))
 return (key,proof_set(a)),'observed'
@dataclass(frozen=True,eq=False)
class Entry:
 row:int
 key:tuple
 query:np.ndarray
 cues:tuple
 proof:frozenset
@dataclass(frozen=True)
class Decision:
 status:str
 row:int|None=None
 similarity:float|None=None
 reason:str=''
 execution_permitted:bool=False
@dataclass(frozen=True,eq=False)
class PoleLedger:
 capacity:int=MAX_CAP
 entries:tuple=()
 def __post_init__(self):
  if type(self.capacity)is not int or not 1<=self.capacity<=MAX_CAP or type(self.entries)is not tuple or len(self.entries)>self.capacity or any(type(e)is not Entry or e.row!=i for i,e in enumerate(self.entries)):raise ValueError('bounded ledger')
 def _current(self,core,e):
  req,status=binding(core,e.key[0],e.cues,e.key[1])
  return req is not None and req[0]==e.key and e.proof<=req[1]
 def decide(self,core,scope,cues,role,q):
  q=vector(q);req,status=binding(core,scope,cues,role)
  if req is None:return Decision('REFUSE',reason=status)
  key,proof=req;matches=[(sim(e.query,q),e.row)for e in self.entries if e.key==key and self._current(core,e)]
  if matches:
   score,row=max(matches,key=lambda z:(z[0],-z[1]))
   if abs(score-THRESHOLD)<=BOUNDARY:return Decision('REFUSE',similarity=score,reason='numeric_boundary')
   if score>THRESHOLD+BOUNDARY:return Decision('MERGE_CANDIDATE',row,score,'same_current_source_key')
  if len(self.entries)>=self.capacity:return Decision('REFUSE',reason='capacity_no_overwrite')
  return Decision('APPEND_CANDIDATE',len(self.entries),reason='distinct_or_unmatched_source_key')
 def observe(self,core,scope,cues,role,q):
  """Explicit detached fixture registration. No native pole/SWR writer."""
  d=self.decide(core,scope,cues,role,q)
  if d.status!='APPEND_CANDIDATE':return self,d
  req,_=binding(core,scope,cues,role)
  if req is None:return self,Decision('REFUSE',reason='source_changed')
  k,p=req;e=Entry(len(self.entries),k,vector(q),tuple(cues),p);return PoleLedger(self.capacity,self.entries+(e,)),d
