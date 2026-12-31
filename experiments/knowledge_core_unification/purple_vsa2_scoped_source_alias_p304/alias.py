"""Scoped source alias observations: M can change while source access Theta stays fixed."""
from dataclasses import dataclass
from hashlib import sha256
import json
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import SourcePlan
import numpy as np
def pin(x):
 if type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("invalid digest")
 return x
def digest(x):return sha256(json.dumps(x,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
@dataclass(frozen=True,slots=True)
class Observation:
 source:str
 scope:str
 role:str
 alias:str
 canonical:str
 def __post_init__(self):
  pin(self.source)
  if not all(type(x)is str and x and x==x.strip().casefold() for x in (self.scope,self.role,self.alias,self.canonical)):raise ValueError("invalid observed alias")
@dataclass(frozen=True,slots=True)
class Memory:
 rows:tuple[Observation,...]=()
 @property
 def sha(self):return digest([list((r.source,r.scope,r.role,r.alias,r.canonical))for r in self.rows])
 def revise(self,rows,*,expected):
  if self.sha!=pin(expected):raise ValueError("stale M")
  rows=tuple(rows)
  if any(type(r)is not Observation for r in rows):raise ValueError("untyped evidence")
  out=tuple(sorted(set(self.rows+tuple(rows)),key=lambda r:(r.scope,r.role,r.alias,r.canonical,r.source)))
  # Conflicting independently observed mappings remain distinct; resolve refuses.
  return Memory(out)
 def resolve(self,scope,role,alias):
  values={r.canonical for r in self.rows if (r.scope,r.role,r.alias)==(scope,role,alias)}
  return (next(iter(values)) if len(values)==1 else None)
 def ambiguous(self,scope,role,alias):
  return len({r.canonical for r in self.rows if (r.scope,r.role,r.alias)==(scope,role,alias)})>1
 def scalar(self,alias):
  # Strong deterministic global alias table cannot express role-conditioned polysemy.
  values=sorted({r.canonical for r in self.rows if r.alias==alias})
  return values[0] if values else None
def coordinate(memory,plan,evidence,scope,role,theta,mean,project,encode,*,expected_memory,expected_source,expected_plan,expected_evidence,mode="axis"):
 if type(memory)is not Memory or type(plan)is not SourcePlan or memory.sha!=pin(expected_memory) or plan.input_digest!=pin(expected_source) or plan.digest!=pin(expected_plan) or digest([plan.input_digest,plan.digest,scope,evidence])!=pin(expected_evidence):raise ValueError("stale or foreign source")
 if mode not in ("axis","joint","global","raw") or type(evidence)is not tuple or len(evidence)!=2 or role not in (0,1):raise ValueError("invalid role evidence")
 # Evidence scope and occurrence are caller's independently validated receipt.
 all_occ=[];role_names=("temperature","moisture")
 for i,rec in enumerate(evidence):
  status,indices=rec
  if type(indices)is not tuple or any(type(j)is not int or not 0<=j<len(plan.spans) or not plan.spans[j].lexical for j in indices) or len(set(indices))!=len(indices):raise ValueError("invalid occurrence")
  all_occ.extend(indices)
  if status=="observed_in_scope" and not indices:raise ValueError("missing occurrence")
 if len(all_occ)!=len(set(all_occ)):raise ValueError("overlapping role evidence")
 if evidence[role][0]!="observed_in_scope":return None,()
 replace={}
 if mode!="raw":
  for i,(status,indices) in enumerate(evidence):
   if status!="observed_in_scope" or (mode=="axis" and i!=role):continue
   for j in indices:
    span=plan.spans[j];raw=span.raw.decode("utf8");alias=raw.strip().casefold()
    if mode!="global" and memory.ambiguous(scope,role_names[i],alias):
     if i==role:return None,((j,"conflict"),)
     continue
    canonical=memory.scalar(alias) if mode=="global" else memory.resolve(scope,role_names[i],alias)
    if canonical:
     # Preserve GPT2 whitespace boundary; only latent projection changes.
     left=raw[:len(raw)-len(raw.lstrip())];right=raw[len(raw.rstrip()):]
     ids=tuple(encode(left+canonical+right));assert ids
     replace[j]=(ids,canonical)
 ids=[t for j,s in enumerate(plan.spans)for t in (replace[j][0]if j in replace else s.ids)]
 v=np.stack([np.asarray(project(t),dtype=np.float32)for t in ids]).sum(0,dtype=np.float32);assert v.shape==(64,) and np.isfinite(v).all() and np.linalg.norm(v)>0
 v=v/np.linalg.norm(v);score=float(np.clip((v-np.asarray(mean))@np.asarray(theta)[:,role],-1,1))
 return score,tuple((j,can)for j,(_,can)in sorted(replace.items()))
