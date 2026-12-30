import unittest
import numpy as np
from local_role_binding_v32 import *
class Test(unittest.TestCase):
 def test_identity_and_roles(self):
  reg=Registry(tuple('R%d'%i for i in range(128)),512);c=LocalChart(reg)
  for ref in reg._ids:
   a=reg.identity(ref)
   for mode in MODES:
    x=c.direction(ref,'sender',mode);y=c.direction(ref,'recipient',mode);self.assertAlmostEqual(x@a,np.sqrt(.75),places=12);self.assertAlmostEqual(y@a,np.sqrt(.75),places=12);self.assertAlmostEqual(x@y,.5,places=12)
 def test_fit_and_unknown(self):
  r=Registry(('A','B','C','D'));c=LocalChart(r);q=anchor('q').astype('<f4');rows=[]
  for ref in r._ids:
   for role in ROLES:
    raw=f'{ref}-{role}'.encode();v=anchor(('test',ref,role)).astype('<f4');rows.append(Observation(ref,role,sha(raw),sha(raw),'fit',0,v.tobytes()))
  f=c.fit(rows);self.assertEqual(f['learned_axes'],4);self.assertEqual(f['parameters'],f['deranged_parameters'])
  for mode in MODES:
   y,meta=c.transport(q,'A','sender',mode);self.assertAlmostEqual(meta['angle'],.35,places=6);self.assertAlmostEqual(meta['norm_ratio'],1,places=6);u,meta=c.transport(q,'foreign','sender',mode);self.assertEqual(u.tobytes(),q.tobytes());self.assertEqual(meta['angle'],0.)
  with self.assertRaises((ValueError,RuntimeError)):c.fit(rows)
 def test_held_refused(self):
  r=Registry(('A','B','C','D'));c=LocalChart(r);q=anchor('q').astype('<f4');o=Observation('A','sender',sha(b'held'),'held','heldout',0,q.tobytes())
  with self.assertRaises((ValueError,RuntimeError)):c.fit([o])
  self.assertIsNone(c.fit_hash)
if __name__=='__main__':unittest.main()
