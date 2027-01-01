import unittest
from panel import make
from read_frame import read
from experiments.knowledge_core_unification.hkb.superposition import _probe
class Tests(unittest.TestCase):
 def setUp(self):
  self.owner,self.seal,self.banks,self.cases,self.places=make('train',57001);p,r,_,self.cue,self.truth=self.cases[0];self.a=self.banks[p,r];self.b=self.banks[self.places[1],r];self.policy={'score':.1,'margin':.001,'coverage':.5}
 def test_no_authority(self):
  f=read(self.a,self.b,self.cue,self.policy);self.assertEqual(f.proposal,self.truth);self.assertFalse(f.execution_permitted or f.source_authority);self.assertTrue(f.witness and f.context_rivals)
 def test_stale(self):
  fr=self.owner.read(_probe(self.truth).wire());self.owner.revoke(fr.pins[0]);f=read(self.a,self.b,self.cue,self.policy);self.assertEqual(f.status,'stale');self.assertIsNone(f.proposal)
 def test_mutated_cache(self):
  cache=dict(self.a.storage);cache[self.truth]=next(v for k,v in cache.items() if k!=self.truth);self.a.storage=cache;self.assertEqual(read(self.a,self.b,self.cue,self.policy).status,'interference')
if __name__=='__main__':unittest.main()
