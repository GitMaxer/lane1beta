"""Same chronological reference, independent STOP allocation by actual teacher content."""
import math
from collections import defaultdict
from dose import key,req
class ContentLedger:
 def __init__(self,ref,per_content):
  self.ref=tuple((key(r),float(r['applied_native_norm']),r['content'])for r in ref)
  req(len(self.ref)==192 and len({k for k,_,_ in self.ref})==192 and type(per_content)is bool,'exact 192-slot reference')
  self.per_content=per_content;self.i=0;self.control=defaultdict(float);self.actual=defaultdict(float)
  for n in range(0,len(self.ref),2):
   a,b=self.ref[n:n+2];req(a[0][0]==b[0][0] and a[0][1:3]==(0,'ONSET') and b[0][1:]==(1,'STOP',50256) and a[0][3]==a[2]==b[2] and all(math.isfinite(z[1])and z[1]>=0 for z in (a,b)),'actual teacher onset->STOP inventory')
 def slot(self,r):
  k=key(r);req(self.i<len(self.ref) and self.ref[self.i][0]==k,'exact reference teacher slot')
  _,v,content=self.ref[self.i];role=k[2];group=f'STOP:{content}' if self.per_content and role=='STOP' else role
  return group,v,content
 def content(self,r):return self.slot(r)[2]
 def offer(self,r):
  group,v,_=self.slot(r);return max(0.,self.control[group]+v-self.actual[group])
 def settle(self,r,actual):
  cap=self.offer(r);group,v,content=self.slot(r);self.control[group]+=v;self.actual[group]+=actual
  req(math.isfinite(actual) and actual>=0 and self.actual[group]<=self.control[group]+2e-5,'rounded native group prefix ceiling')
  self.i+=1
  return dict(reference_slot=self.i-1,reference_step=v,reference_prefix=self.control[group],actual_prefix=self.actual[group],allowed_step=cap,role=r['role'],group=group,content=content)
 def summary(self):
  req(self.i==len(self.ref),'complete 192 reference slots')
  return dict(reference=dict(self.control),actual=dict(self.actual),underfill={r:self.control[r]-self.actual[r] for r in self.control},positions=self.i)
