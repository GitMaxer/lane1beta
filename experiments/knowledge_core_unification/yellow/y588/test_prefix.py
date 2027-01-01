import unittest,copy
from types import SimpleNamespace
import torch
from experiments.knowledge_core_unification.yellow.y588.prefix import receipt,verify,match,no_authority,observe,PrefixStop,PrefixRefusal
class Local:
 def step(self,*a,**kw):return None
class Mesh:
 def integrate(self,*a,**kw):return None
class Column(Local):
 def __init__(self):self.pyr=Local();self.dendrite=Local()
 def step(self):self.pyr.step();self.dendrite.step()
class Moe:
 global_clock_tick=3
 def __init__(self):self.columns=[Column() for i in range(4)];self.synaptic_mesh=Mesh()
 def route_top_k_columns(self,*a,**kw):return [2,0],torch.tensor([.25,0,.75,0])
 def step(self,forced=False,early=False):
  if early:self.columns[0].step()
  ids,_=self.route_top_k_columns(torch.ones(2),forced_expert_ids=[2,0] if forced else None)
  for z in ids:self.columns[z].step()
  self.synaptic_mesh.integrate()
class Test(unittest.TestCase):
 def core(self):return SimpleNamespace(moe_cortex=Moe(),chemistry=SimpleNamespace(tick=3))
 def test_no_authority_and_mutations(self):
  r=receipt([2,0],torch.tensor([.25,0,.75,0]),[3,3],'a'*64);self.assertTrue(verify(r));self.assertFalse(no_authority(r)['physical_authority'])
  for k,v in [('active',[0,2]),('physical_authority',True),('tick',[3,4])]:
   t={**r,k:v}
   with self.assertRaises(PrefixRefusal):verify(t)
  s=receipt([0,2],torch.tensor([.25,0,.75,0]),[3,3],'a'*64)
  with self.assertRaises(PrefixRefusal):match(r,s)
  for ids,g in [([1,0],[.25,0,.75,0]),([0,0],[1.,0,0,0]),([0,2],[.25,.1,.65,0])]:
   with self.assertRaises(PrefixRefusal):receipt(ids,torch.tensor(g),[3,3],'a'*64)
 def test_scoped_sentinel_and_full_same_router(self):
  core=self.core();stop=PrefixStop('test')
  with self.assertRaises(PrefixStop) as err:
   with observe(core,stop) as p:core.moe_cortex.step()
  self.assertIs(err.exception,stop);self.assertEqual(sum(p['counts'].values()),0);self.assertEqual(len(p['records']),1)
  self.assertNotIn('step',vars(core.moe_cortex));self.assertNotIn('route_top_k_columns',vars(core.moe_cortex))
  with observe(core) as f:core.moe_cortex.step()
  self.assertTrue(match(p['records'][0],f['records'][0]));self.assertEqual(f['counts'],dict(column=2,dendrite=2,pyr=2,mesh=1))
 def test_refuse_forced_or_prelocal(self):
  for kw in ({'forced':True},{'early':True}):
   core=self.core()
   with self.assertRaises(PrefixRefusal):
    with observe(core,PrefixStop('test')):core.moe_cortex.step(**kw)
   self.assertNotIn('step',vars(core.moe_cortex));self.assertNotIn('step',vars(core.moe_cortex.columns[0]))
if __name__=='__main__':unittest.main()
