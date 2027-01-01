import json,unittest
from pathlib import Path as FilePath
from panel import create
from retrieval import *
from factor import Theta
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  x=json.loads(FilePath('../purple-hkb-factor-access-jan01/policy.json').read_bytes())['locked'];cls.theta=Theta(**x['theta']);cls.policy=x['policies']['learned'];cls.b,cls.samples,cls.reg,cls.scope,cls.clock,*_=create(63001)
 def p(self,q):return prepare(self.b,self.reg,self.scope,self.clock,q,self.theta,self.policy)
 def test_exact_strategies_no_false_mixed_fact(self):
  for q in self.samples:
   p=self.p(q);r=resonate(p);d=[certify(self.b,p,q,m,r.proposal) for m in ('flat','exhaustive','bound','recurrent_bound')];self.assertEqual(len({(v.status,v.candidate,v.nodes) for v in d}),1);self.assertFalse(any(v.source_authority or v.execution_permitted for v in d))
   if d[0].candidate:
    path=next(x for x in p.paths if x.id==d[0].candidate);self.assertEqual((path.context,path.role,path.nodes),q.expected)
 def test_near_collision_and_mixed_cues_refuse(self):
  for q in self.samples:
   if q.kind=='known_path':continue
   p=self.p(q);self.assertIsNone(certify(self.b,p,q,'bound').candidate)
 def test_explicit_nonconvergence(self):
  p=self.p(self.samples[0]);r=resonate(p,max_iter=1);self.assertEqual(r.status,'nonconverged');self.assertIsNone(r.proposal);self.assertEqual(len(r.marginals),6)
 def test_cycle_and_unqualified_paths(self):
  for q in self.samples:
   if q.kind not in ('cycle','missing','weak','conflict'):continue
   p=self.p(q);self.assertEqual(p.status,'unresolved');self.assertTrue(p.unresolved);self.assertIsNone(resonate(p).proposal)
 def test_source_revision_and_revoke_stale(self):
  b,s,reg,scope,clock,d,ops,w=create(63007);q=s[0];p=prepare(b,reg,scope,clock,q,self.theta,self.policy);ops[0]();self.assertEqual(certify(b,p,q,'bound').status,'stale');p=prepare(b,reg,scope,clock,q,self.theta,self.policy);ops[1]();self.assertEqual(certify(b,p,q,'bound').status,'stale');p=prepare(b,reg,scope,clock,q,self.theta,self.policy);prior=b._state();ops[2]();self.assertEqual(prior[1:],b._state()[1:]);self.assertEqual(certify(b,p,q,'bound').status,'stale');fresh=prepare(b,reg,scope,clock,q,self.theta,self.policy);self.assertEqual(fresh.status,'unresolved');self.assertIsNone(resonate(fresh).proposal)
 def test_competitor_bound_does_not_prune_unresolved(self):
  q=next(x for x in self.samples if x.kind=='missing');p=self.p(q);x=certify(self.b,p,q,'bound');self.assertEqual(x.status,'unresolved');self.assertFalse(x.certified_skipped);self.assertIsNone(x.candidate)
if __name__=='__main__':unittest.main()
