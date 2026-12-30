"""Read-only bounded source-proof cascade; geometry never authorizes result."""
from dataclasses import dataclass
import numpy as np
from banked_bipolar import BankedBipolar,commitment
from osc_recognition import require
MODES=('full1','full3','first3','progressive')
@dataclass(frozen=True,slots=True)
class Receipt:
 status:str
 pointer:int|None
 reads:int
 attempts:int
 rejected:tuple
 stages:tuple

def query(s,path,revision,mode,score=None):
 require(type(s)is BankedBipolar and mode in MODES and len(s.banks)==4,'four bank bounded query');e=s.directory.get(path)
 if e is None or type(revision)is not int or e.revision!=revision:return Receipt('unqualified',None,0,0,(),())
 read=0;attempts=0;bad=set();rejected=[];stages=[];sum_scores=np.zeros(s.vocab,dtype=np.int64)
 if score is None:score=lambda b,x:b.scores(x)
 def add(n):
  nonlocal read
  while read<n:
   v=score(s.banks[read],path);require(v.shape==(s.vocab,)and v.dtype.kind=='i','exact integer bank score');sum_scores[:]+=v;read+=1
 def verify(p):
  nonlocal attempts
  require(s.directory.get(path)is e,'current revision changed during query');attempts+=1
  if e.digest==commitment(path,revision,p):return True
  rejected.append(p);bad.add(p);return False
 def finish(p):return Receipt('verified',p,read,attempts,tuple(rejected),tuple(stages))
 if mode=='progressive':
  for n in (1,2,4):
   add(n);order=np.argsort(-sum_scores,kind='stable');p=next((int(i)for i in order if int(i)not in bad),None)
   if p is None:break
   stages.append((n,p))
   if verify(p):return finish(p)
 else:
  n=1 if mode=='first3'else 4;add(n);limit=1 if mode=='full1'else 3
  for i in np.argsort(-sum_scores,kind='stable')[:limit]:
   p=int(i);stages.append((n,p))
   if verify(p):return finish(p)
 require(attempts<=3,'proof budget');return Receipt('unresolved',None,read,attempts,tuple(rejected),tuple(stages))
