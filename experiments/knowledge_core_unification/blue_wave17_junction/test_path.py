import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .benchmark import fixture,FACETS
from .junction import fit,infer
from .path import compile_path,read
from ..hkb.bound_world import calibration,HOME,PATHS
from ..hkb.trajectory import freeze

class PathTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.dims=fixture(11411,'overlap-noisy',72,36,36);cls.model,_,_=fit(cls.owner,cls.fq,cls.cq,FACETS);cls.cal,cls.maps,_=calibration(11411);cls.program=freeze(cls.cal,HOME,('a','b'))
 def test_direct_path_vs_full_dense_pushforward(self):
  _,full,_=infer(self.owner,self.model,{},FACETS,location=self.model.location)
  for path in PATHS:
   plan=compile_path(self.owner,self.model,self.program,path);axes=tuple(d for _,d,_ in plan.mapping);truth=full.copy()
   # Compose from independently stored synthetic world map; not from plan.
   mapping={i:(i,(0,1,2))for i in FACETS}
   for op in path:
    mapping={i:(self.maps[op][d][0],tuple(self.maps[op][d][1][j]for j in p))for i,(d,p) in mapping.items()}
   self.assertEqual(tuple((i,*mapping[i])for i in FACETS),plan.mapping)
   for j,(_,_,perm) in enumerate(plan.mapping):truth=np.take(truth,np.argsort(perm),axis=j)
   st,q,r=read(self.owner,self.model,self.program,plan,{},axes,location=self.model.location);self.assertEqual(st,'inferred_candidate_only');np.testing.assert_allclose(q,truth,atol=1e-14,rtol=0)
   # Conditional terminal evidence; ordered output reversed.
   maximum=np.unravel_index(truth.argmax(),truth.shape);cue={axes[1]:int(maximum[1]),axes[3]:int(maximum[3])};targets=(axes[5],axes[0]);st,q,r=read(self.owner,self.model,self.program,plan,cue,targets,location=self.model.location)
   expect=truth[:,maximum[1],:,maximum[3],:,:].sum(axis=(1,2)).T;expect/=expect.sum();self.assertEqual(st,'inferred_candidate_only');np.testing.assert_allclose(q,expect,atol=1e-14,rtol=0)
 def test_order_and_forged_law_refusal(self):
  a=compile_path(self.owner,self.model,self.program,('a','b'));b=compile_path(self.owner,self.model,self.program,('b','a'));self.assertNotEqual(a.mapping,b.mapping)
  bad=replace(self.program,laws=(replace(self.program.laws[0],destination=tuple(reversed(self.program.laws[0].destination))),*self.program.laws[1:]),digest='');bad=replace(bad,digest=sha256(bad.packed()).hexdigest());self.assertTrue(bad.current())
  with self.assertRaisesRegex(ValueError,'not reproduced'):compile_path(self.owner,self.model,bad,('a',))
  forged=replace(a,mapping=a.mapping[::-1]);self.assertEqual(read(self.owner,self.model,self.program,forged,{},(a.mapping[0][1],),location=self.model.location)[0],'stale')
 def test_revoked_program_refuses(self):
  c,m,_=calibration(11421);p=freeze(c,HOME,('a','b'));plan=compile_path(self.owner,self.model,p,('a',));pin=next(iter(c._active.values()))[0];from ..hkb.body import _receipt;c.revoke(_receipt(pin));self.assertEqual(read(self.owner,self.model,p,plan,{},(plan.mapping[0][1],),location=self.model.location)[0],'stale')

if __name__=='__main__':unittest.main()
