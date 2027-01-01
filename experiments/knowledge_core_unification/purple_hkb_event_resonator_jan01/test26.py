import unittest
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import require
from geometry26 import *
from solver26 import *
from pages26 import revise,shapes,source_verify,event,blocks,grouping,pack
class Tests(unittest.TestCase):
 def setUp(self):self.w=build(77901,(256,3,8));self.b=Book(self.w);self.body=self.w['body']
 def test_stock_not_compositional(self):
  a=self.b.audit();self.assertEqual(a['anchors_exact'],a['anchors']);self.assertEqual(a['nonanchor_exact'],0);self.assertGreater(a['nonanchor_mean'],.4)
 def test_immutable_book_source_proof(self):
  self.assertFalse(self.b.verify_candidate(0)['source_authority'])
  with self.assertRaises(ValueError):self.b.product.setflags(write=True)
  self.b.product=self.b.product.copy()
  with self.assertRaises(ValueError):self.b.current()
 def test_actual_weak_hidden_competitor_refuses(self):
  key=self.b.keylist[0];c=key[1];p=key[3];obj=key[5];prior=full(self.body.owner,key).evidence.identity;other=next(o for o in self.w['objects'] if o!=prior)
  op=Write(packet('weak-competing-event','foreign-single-group',obj,p,other,field(np.random.default_rng(42)),field(np.random.default_rng(43)),(self.w['tag'],c,0)),None)
  change=self.body.write((op,));self.assertEqual(change.status,'source_and_memory_current')
  with self.assertRaises(ValueError):self.b.current()
  with self.assertRaises(ValueError):Book(self.w)
 def test_actual_revoke_incomplete_roster_refuses(self):
  k=self.b.keylist[0];pin=self.b.proofs[k][0][0];change=self.body.write((Revoke(pin),));self.assertEqual(change.status,'source_and_memory_current')
  with self.assertRaises(ValueError):self.b.verify_candidate(0)
  with self.assertRaises(ValueError):Book(self.w)
 def test_source_only_ABA_same_M_stale(self):
  st=self.body._state();k=self.b.keylist[0];obj=k[5];other=next(o for o in self.w['objects'] if o!=obj);p=k[3];scope=self.w['tag']+'-aba';f=field(np.random.default_rng(17));ops=tuple(Write(packet('aba-event',f'aba-witness-{i}',obj,p,other,f,f,(scope,k[1],0)),None) for i in (0,1))
  rep=KnowledgeBody.loads(self.body.owner.dumps());pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
  ch=self.body.write(ops+tuple(Revoke(p) for p in pins));self.assertEqual(ch.status,'source_and_memory_current');self.assertEqual(self.body._state()[1:],st[1:]);self.assertGreater(self.body._state()[0],st[0])
  with self.assertRaises(ValueError):self.b.current()
 def test_exact_bound_and_event_never_authority(self):
  work=Work(self.b);found_cycle=False
  for i,q in enumerate(panel(self.b,77901)):
   p=work.prepare(q);a,_=flat(p);z,_=exact_bound(p);self.assertEqual((a['top'],a['runner'],a['status']),(z['top'],z['runner'],z['status']))
   if q['kind']=='alias_no_bound':self.assertEqual(a['status'],'cue_abstain')
   r,stats=resonance(p,4,77901+i);self.assertLessEqual(stats['events'],4*CAP);self.assertEqual(stats['cycles'],0)
   s,x=resonance(p,4,77901+i,True);found_cycle|=x['cycles']>0
  self.assertTrue(found_cycle)
 def test_stock_page_source_verification_and_noise(self):
  page=max(self.b.m.pages,key=lambda p:len(p.slots));A=page.design(self.b.m.seed);G=A.T@A;x0=pack(page,self.b.fields);shape=shapes(page);revise(self.w,page,1,np.random.default_rng(88));b=Book(self.w);current=next(p for p in b.m.pages if shapes(p)==shape);x,r=event(A,G,current.vector,x0,blocks(current),grouping(current));self.assertTrue(source_verify(b,current,x,A,current.vector));self.assertEqual(r['events'],1)
  self.assertFalse(source_verify(b,current,x,A,current.vector+np.random.default_rng(1).normal(0,.01,len(current.vector))))
if __name__=='__main__':unittest.main()
