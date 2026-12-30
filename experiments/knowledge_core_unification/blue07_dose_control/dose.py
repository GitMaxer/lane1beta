"""Prefix-causal per-phase ceiling from earlier real reference writer receipts."""
import math
from collections import defaultdict
def req(v,m):
 if not v:raise RuntimeError(m)
def key(r):return r['lesson_id'],r['position'],r['role'],r['target']
class DoseLedger:
 def __init__(self,ref):
  self.ref=tuple((key(r),float(r['applied_native_norm']))for r in ref)
  req(len(self.ref)==192 and len({k for k,_ in self.ref})==192 and all(k[2]in ('ONSET','STOP') and math.isfinite(v) and v>=0 for k,v in self.ref),'fixed chronological reference')
  self.i=0;self.control=defaultdict(float);self.actual=defaultdict(float)
 def offer(self,r):
  k=key(r);req(self.i<len(self.ref) and self.ref[self.i][0]==k,'exact reference teacher slot')
  role=k[2];next_ref=self.control[role]+self.ref[self.i][1]
  return max(0.,next_ref-self.actual[role])
 def settle(self,r,actual):
  cap=self.offer(r);k=key(r);role=k[2];self.control[role]+=self.ref[self.i][1];self.actual[role]+=actual
  req(math.isfinite(actual) and actual>=0 and self.actual[role]<=self.control[role]+2e-5,'rounded native per-phase prefix ceiling')
  self.i+=1
  return dict(reference_slot=self.i-1,reference_step=self.ref[self.i-1][1],reference_prefix=self.control[role],actual_prefix=self.actual[role],allowed_step=cap,role=role)
 def summary(self):
  req(self.i==len(self.ref),'complete 192 reference slots')
  return dict(reference=dict(self.control),actual=dict(self.actual),underfill={r:self.control[r]-self.actual[r] for r in self.control},positions=self.i)
