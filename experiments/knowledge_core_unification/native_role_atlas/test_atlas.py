import unittest
import numpy as np
import torch
from atlas import Atlas,Observation,MODES
from pilot_scope import LiteralOccurrence,Registry

def occ(tag,identity,role,source=None,raw=None,revision=0):
 raw=raw or(f'{identity} context {tag}'.encode());i=raw.index(identity.encode());return LiteralOccurrence('s',source or tag,revision,tag,raw,i,i+len(identity.encode()),role,'person',identity)
class Test(unittest.TestCase):
 def setUp(self):
  self.r=Registry();self.obs=[];self.keys=[];rng=np.random.default_rng(77)
  for i,(name,role)in enumerate((('Lena','giver'),('Lena','receiver'),('Noah','giver'),('Noah','receiver'))):
   for j in range(2):
    z=occ(f'{name}:{role}:{j}',name,role);self.r.add(z);q=np.eye(64)[i]+.3*np.eye(64)[10+j]+.03*rng.normal(size=64);read=np.eye(12)[i]+(.2+j*.4)*np.eye(12)[8+i];self.obs.append(Observation(z,q,read))
  self.a=Atlas(self.r,tuple(self.obs));self.h=occ('held','Lena','giver');self.r.add(self.h);self.q=torch.nn.functional.normalize(torch.eye(64)[0]+.2*torch.eye(64)[14],dim=0)
 def test_no_held_labels_and_matched_geodesic(self):
  vals=[self.a.transport(self.h.raw.decode(),self.h,self.q,m)for m in MODES]
  self.assertTrue(all(x.source_authority and not x.execution_permitted and x.key==self.h.key for x in vals))
  angles=[x.angle for x in vals[1:]];self.assertTrue(all(abs(t-angles[0])<1e-12 for t in angles));self.assertGreater(angles[0],0);self.assertLessEqual(angles[0],.25)
  for x in vals[1:]:self.assertAlmostEqual(float(x.vector.norm()),1.,places=6);self.assertAlmostEqual(float(x.vector@self.q),np.cos(x.angle),places=6)
  self.assertNotEqual(vals[1].vector.tolist(),vals[3].vector.tolist());self.assertNotEqual(vals[1].vector.tolist(),vals[4].vector.tolist())
  self.assertLess(self.a.calibration['between_nuisance_max'],1e-6)
 def test_unknown_wrong_raw_revoked_and_ambiguity_refuse(self):
  u=occ('unknown','Iris','giver');self.r.add(u);z=self.a.transport(u.raw.decode(),u,self.q,'physiology');self.assertFalse(z.source_authority);self.assertTrue(torch.equal(z.vector,torch.nn.functional.normalize(self.q,dim=0)))
  self.assertEqual(self.a.transport('wrong',self.h,self.q,'physiology').status,'NO_SOURCE_AUTHORITY')
  raw=b'Lena and Noah act';x=occ('mixed-a','Lena','giver','mixed',raw);y=occ('mixed-b','Noah','giver','mixed',raw);self.r.add(x);self.r.add(y);self.assertEqual(self.a.transport(raw.decode(),x,self.q,'physiology').reason,'ambiguous_current_role_literals')
  self.r.revoke(self.obs[0].receipt.occurrence_id);self.assertEqual(self.a.transport(self.h.raw.decode(),self.h,self.q,'physiology').reason,'calibration_source_revoked')
 def test_calibration_current_and_independent_only(self):
  with self.assertRaises(ValueError):Observation(self.h,self.q.numpy(),np.ones(8),split='held')
  with self.assertRaises(ValueError):Atlas(self.r,tuple(self.obs+[self.obs[0]]))
  self.r.revoke(self.obs[0].receipt.occurrence_id)
  with self.assertRaises(ValueError):Atlas(self.r,tuple(self.obs))
 def test_no_measured_physical_sensitivity_refuses(self):
  x=tuple(Observation(a.receipt,a.q,np.ones_like(a.physical))for a in self.obs)
  with self.assertRaisesRegex(ValueError,'no measured within-key physical sensitivity'):Atlas(self.r,x)
if __name__=='__main__':unittest.main()
