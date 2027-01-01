import unittest
from experiments.knowledge_core_unification.yellow.y599.chain import Boundary,_OneUse
class Chain(unittest.TestCase):
 def setUp(self):
  self.bound=Boundary(1,2,7,'a'*64,'b'*64,11,'c'*64,'d'*64,'e'*64,'f'*64,'1'*64,(10,10),'2'*64,True,True)
  self.kw=dict(owner_scope=1,life_scope=2,mutation_epoch=7,plan_sha='a'*64,chain_sha='b'*64,next_tick=11,source_pin='c'*64,h_sha='d'*64,observed_clock=(10,10),inside_same_stack=True,no_intervening_callback_or_mutation=True)
 def test_exact_one_use(self):
  s=object();t=_OneUse(self.bound,s);b,x=t.consume(**self.kw);self.assertIs(x,s);self.assertEqual(b.group()['sha'],'e'*64);self.assertFalse(b.receipt()['physical_authority'])
  with self.assertRaises(ValueError):t.consume(**self.kw)
 def test_stale_all_boundaries(self):
  for k,v in [('owner_scope',2),('life_scope',3),('mutation_epoch',8),('plan_sha','0'*64),('chain_sha','0'*64),('next_tick',12),('source_pin','0'*64),('h_sha','0'*64),('observed_clock',(11,11)),('inside_same_stack',False),('no_intervening_callback_or_mutation',False)]:
   t=_OneUse(self.bound,object())
   with self.assertRaises(ValueError):t.consume(**{**self.kw,k:v})
   with self.assertRaises(ValueError):t.consume(**self.kw)
 def test_explicit_invalidation(self):
  t=_OneUse(self.bound,object());t.invalidate()
  with self.assertRaises(ValueError):t.consume(**self.kw)
if __name__=='__main__':unittest.main()
