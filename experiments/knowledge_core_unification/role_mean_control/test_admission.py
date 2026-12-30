import unittest
import numpy as np
from admission import RidgeAdmission,MIN_GAIN
from native_role_bridge import Observation,query_sha
OWNER='1'*64;RUNTIME='2'*64;SCOPE='synthetic_fixture'
def obs(a,c,q):return Observation(f'{a}:{c}',f'a{a}',f'source:{a}:{c}',1,f'ctx:{c}',tuple(map(float,np.eye(16)[a])),tuple(map(float,q)),query_sha(q),OWNER,RUNTIME,SCOPE)
def fixture():
 t=[];cal=[];test=[]
 for a in range(3):
  for c in range(6):
   q=np.eye(64)[a]+.01*np.eye(64)[10+c] if c<4 else .5*np.eye(64)[a]+np.eye(64)[20+c]
   (t if c<2 else cal if c<4 else test).append(obs(a,c,q))
 return t,cal,test
class Tests(unittest.TestCase):
 def test_equal_high_refused(self):
  t,c,_=fixture();x=RidgeAdmission.fit(t,c,scope=SCOPE);self.assertFalse(x.admitted);self.assertTrue(all(min(v['ridge'])>.99 and min(v['mean'])>.99 for v in x.evidence.values()));self.assertTrue(all(v['gain']<MIN_GAIN for v in x.evidence.values()))
  with self.assertRaises(ValueError):x.qualified_map(owner_sha=OWNER,runtime_sha=RUNTIME,scope=SCOPE)
 def test_constructive_superior_shrinkage(self):
  t=[];c=[]
  for a in range(3):
   d=np.eye(16)[0]+.02*np.eye(16)[a+1]
   for k in range(4):
    q=np.eye(64)[0]+.4*np.eye(64)[10+a] if k<2 else np.eye(64)[0]
    o=Observation(f'{a}:{k}',f'a{a}',f'source:{a}:{k}',1,f'ctx:{k}',tuple(map(float,d)),tuple(map(float,q)),query_sha(q),OWNER,RUNTIME,SCOPE)
    (t if k<2 else c).append(o)
  x=RidgeAdmission.fit(t,c,scope=SCOPE);self.assertTrue(x.admitted);self.assertTrue(all(v['gain']>=MIN_GAIN for v in x.evidence.values()));self.assertIs(x.qualified_map(owner_sha=OWNER,runtime_sha=RUNTIME,scope=SCOPE),x.candidate)
 def test_cross_global_overlap(self):
  # Per-anchor contexts disjoint, global IDs reused across anchors.
  t=[];c=[]
  for a in range(3):
   for k in (a,a+1):t.append(obs(a,k,np.eye(64)[a]))
   for k in (a+2,a+3):c.append(obs(a,k,np.eye(64)[a]))
  with self.assertRaisesRegex(ValueError,'global'):RidgeAdmission.fit(t,c,scope=SCOPE)
 def test_low_support(self):
  t,c,_=fixture()
  with self.assertRaisesRegex(ValueError,'insufficient'):RidgeAdmission.fit(t,c[::2],scope=SCOPE)
 def test_external_shift_no_admission_mutation(self):
  t,c,z=fixture();x=RidgeAdmission.fit(t,c,scope=SCOPE);rows=x.evaluate_external(z);self.assertFalse(x.admitted);self.assertTrue(all(r['mean_cos']<.6 and r['ridge_cos']<.6 and not r['execution_permitted']for r in rows))
  with self.assertRaisesRegex(ValueError,'overlap'):x.evaluate_external(c)
 def test_stale(self):
  from dataclasses import replace
  t,c,z=fixture();x=RidgeAdmission.fit(t,c,scope=SCOPE)
  with self.assertRaisesRegex(ValueError,'stale'):x.evaluate_external([replace(z[0],owner_sha256='3'*64)])
  with self.assertRaisesRegex(ValueError,'stale'):replace(x,admitted=True).qualified_map(owner_sha='3'*64,runtime_sha=RUNTIME,scope=SCOPE)
if __name__=='__main__':unittest.main()
