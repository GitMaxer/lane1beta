import unittest
import numpy as np
from local_identity_geometry_v29 import *

def obs(reg,refs,split,axis,window=0):
 out=[]
 for r in refs:
  a=reg.identity(r)
  for i,role in enumerate(ROLES):
   raw=f'{split} {r} {role} {window}'.encode();v=unit(a+(1 if i==0 else -1)*project(axis,a)).astype('<f4');out.append(Observation(r,role,sha(raw),sha(raw),split,window,v.tobytes()))
 return out
class Test(unittest.TestCase):
 def test_positive_and_negative_cal(self):
  reg=Registry(tuple('R%d'%i for i in range(8)),512);a=Axis(reg);latent=project(anchor(('synthetic',1)),a.base);f=obs(reg,reg._ids[:4],'fit',latent);c=obs(reg,reg._ids[4:6],'cal',latent);h=obs(reg,reg._ids[6:],'heldout',latent)
  self.assertTrue(a.fit(f,c)['qualified']);self.assertTrue(all(x['active']>x['fixed']for x in a.alignment(h).values()));b=Axis(reg);self.assertFalse(b.fit(f,obs(reg,reg._ids[4:6],'cal',-latent))['qualified']);self.assertTrue(np.array_equal(b.direction('R0','sender','active'),b.direction('R0','sender','fixed')))
 def test_admit_and_old_slot(self):
  reg=Registry(('Rold',),128);a=Axis(reg);before=a.direction('Rold','sender','fixed');q=anchor('q').astype('<f4')
  def batch(w):return [Observation('Rnew',r,sha(f'{w}-{r}'.encode()),f'{w}-{r}','observe',w,q.tobytes())for r in ROLES]
  self.assertEqual(reg.admit(batch(0),0),());self.assertEqual(reg.admit(batch(1),1),('Rnew',));self.assertEqual(reg.slot('Rold'),0);self.assertTrue(np.array_equal(a.direction('Rold','sender','fixed'),before));snap=reg.snapshot()
  with self.assertRaises((ValueError,RuntimeError)):reg.admit(batch(1),2)
  self.assertEqual(reg.snapshot(),snap)
 def test_no_unknown_transport_and_matched_norm(self):
  r=Registry(('A','B','C','D'));a=Axis(r);q=anchor('q').astype('<f4');y,m=a.transport(q,'unknown','sender');self.assertEqual(q.tobytes(),y.tobytes());self.assertEqual(m['angle'],0.)
  for ref in r._ids:
   for role in ROLES:
    _,m=a.transport(q,ref,role);self.assertAlmostEqual(m['angle'],ANGLE,places=6);self.assertAlmostEqual(m['norm_ratio'],1,places=6)
 def test_ref_and_raw_split_isolation(self):
  r=Registry(tuple('R%d'%i for i in range(6)));a=Axis(r);d=project(anchor('z'),a.base);f=obs(r,r._ids[:2],'fit',d);c=obs(r,r._ids[2:4],'cal',d);a.fit(f,c);h=obs(r,r._ids[4:],'heldout',d);from dataclasses import replace;h[0]=replace(h[0],source_sha=f[0].source_sha)
  with self.assertRaises((ValueError,RuntimeError)):a.alignment(h)
if __name__=='__main__':unittest.main()
