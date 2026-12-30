"""Fixed train-reference per-phase total ceiling with strict actual-dose equivalence."""
import math
from collections import defaultdict
FRACTION=.65
ABS_TOL=2e-4
REL_TOL=1e-5
ROLES=('ONSET','STOP')
def req(v,m):
 if not v:raise RuntimeError(m)
def key(r):return r['lesson_id'],r['position'],r['role'],r['target']
class EqualDoseLedger:
 def __init__(self,ref):
  self.ref=tuple((key(r),float(r['applied_native_norm']))for r in ref)
  req(len(self.ref)==192 and len({k for k,_ in self.ref})==192 and all(k[2]in ROLES and math.isfinite(v) and v>=0 for k,v in self.ref),'fixed chronological train reference')
  self.reference={r:math.fsum(v for k,v in self.ref if k[2]==r) for r in ROLES}
  req(all(v>0. for v in self.reference.values()),'no zero reference budget')
  self.target={r:FRACTION*v for r,v in self.reference.items()}
  self.i=0;self.actual=defaultdict(list)
 def offer(self,r):
  k=key(r);req(self.i<len(self.ref) and self.ref[self.i][0]==k,'exact reference teacher slot')
  role=k[2]
  return max(0.,self.target[role]-math.fsum(self.actual[role]))
 def settle(self,r,actual):
  cap=self.offer(r);role=r['role']
  req(math.isfinite(actual) and actual>=0 and actual<=cap+2e-5,'rounded native per-phase ceiling')
  self.actual[role].append(actual);self.i+=1
  prefix=math.fsum(self.actual[role])
  req(prefix<=self.target[role]+2e-5,'per-phase total ceiling')
  return dict(reference_slot=self.i-1,reference_step=self.ref[self.i-1][1],actual_prefix=prefix,target=self.target[role],allowed_step=cap,role=role)
 def summary(self):
  req(self.i==len(self.ref),'complete 192 reference slots')
  actual={r:math.fsum(self.actual[r]) for r in ROLES}
  delta={r:self.target[r]-actual[r] for r in ROLES}
  tol={r:max(ABS_TOL,REL_TOL*self.target[r])for r in ROLES}
  ok=all(abs(delta[r])<=tol[r]for r in ROLES)
  return dict(reference=self.reference,target=self.target,actual=actual,underfill=delta,tolerance=tol,total_actual=math.fsum(actual.values()),total_target=math.fsum(self.target.values()),positions=self.i,qualified=ok)
