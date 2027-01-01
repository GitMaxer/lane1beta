import unittest,copy
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y473.test_sparse_codec import tree
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,transition
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y485.online import pack,pair,digest
from experiments.knowledge_core_unification.yellow.y592.guard import cert,verify_cert,admit_actual
class Guard(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  w=world(55721,12);m=Memory.acquire(w.body,('sense',),width=512,seed=55721);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));g=choose(q.packet.h()>0,(7,7,7,7),(True,)*4,active_cap=2);cs,cls.p=build(q,m,g,[tree(set()) for _ in range(4)])
 def setUp(self):
  self.s=start(self.p,10);self.ch=dict(tick=10,phase='awake',atp=[.2]*4,ado=[.8]*4,global_ado=.1);self.group=dict(sha='a'*64,weight='b'*64,rng='c'*64,clock=[10,10],snapshot_sha='d'*64,source_unchanged=True,same_life=True)
 def args(self):return (self.p,self.s,self.ch,'correct',self.group,self.p.source_pin,self.p.h_sha)
 def test_no_choice_and_scope(self):
  c=cert(*self.args());self.assertTrue(verify_cert(c,*self.args()));self.assertFalse(c['physical_authority']);self.assertEqual(c['decision']['subset'],())
  for k,v in [('sha','e'*64),('rng','f'*64),('clock',[11,11]),('source_unchanged',False)]:
   old=self.group[k];self.group[k]=v
   with self.assertRaises(ValueError):verify_cert(c,*self.args())
   self.group[k]=old
 def test_nonempty_and_stale(self):
  c=cert(*self.args());self.ch['atp']=[.9]*4;self.ch['ado']=[.1]*4
  with self.assertRaises(ValueError):cert(*self.args())
  with self.assertRaises(ValueError):verify_cert(c,*self.args())
 def test_real_zero_stock_tick_and_mutations(self):
  c=cert(*self.args());sp=np.zeros((4,1,128),'f4');sp[1,0,0]=1;src=np.full((1,128),-1,'i8');src[0,0]=1;frame=dict(tick=11,active=[1,2],spikes=pack(sp),source=pack(src));ns,r=transition(self.p,self.s,c['decision'],[None]*4,frame,[None]*4);actual=dict(receipt=r)
  self.assertEqual(admit_actual(c,*self.args(),actual,tonic_units=0),ns);self.assertEqual(ns.index,1);self.assertEqual(ns.cursor,self.s.cursor)
  with self.assertRaises(ValueError):admit_actual(c,*self.args(),actual,tonic_units=1)
  a=copy.deepcopy(actual);a['receipt']['qualified']=[False,True,False,False]
  with self.assertRaises(ValueError):admit_actual(c,*self.args(),a,tonic_units=0)
if __name__=='__main__':unittest.main()
