import unittest
from itertools import combinations,product
from fractions import Fraction
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
if __package__:
 from .minimax_schedule import plan,schedule,inverse,vertex_peak_ratio,_schedule_values,PacketPin
else:
 from minimax_schedule import plan,schedule,inverse,vertex_peak_ratio,_schedule_values,PacketPin

class Test(unittest.TestCase):
 def test_exact_oracle_count_minimax(self):
  c=(BranchCodec((0,1),(0,1),(.4,.8),2,2,'a'*64),BranchCodec((0,1,2),(0,1),(.5,1.2),2,2,'b'*64))
  n=0
  for bits in range(1,256):
   op=np.array([(bits>>i)&1 for i in range(8)],dtype=bool).reshape(2,2,2)
   avail=[tuple((t,b) for t in range(2) for b in range(2) if op[t,z,b]) for z in range(2)]
   if any(len(s)<len(co.positions) for s,co in zip(avail,c)):
    with self.assertRaises(ValueError):plan(c,op,support_version='oracle-v1')
    continue
   expected=[]
   for a,b in product(combinations(avail[0],2),combinations(avail[1],3)):
    costs=[Fraction(0)]*2
    for z,rows in enumerate((a,b)):
     for t,j in rows:costs[t]+=1/Fraction.from_float(c[z].gains[j])
    expected.append((max(costs),sum(costs)))
   mp=plan(c,op,support_version='oracle-v1');self.assertEqual((Fraction(*mp.peak_raw_bound),Fraction(*mp.total_raw_bound)),min(expected));n+=1
  self.assertEqual(n,55)
 def setUp(self):
  self.cs=tuple(BranchCodec(tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)),tuple(range(7)),(.4,.8,.2,.9,.3,.5,.6),7,7,str(z+1)*64) for z in range(2))
  self.op=np.ones((3,2,7),dtype=bool);self.mp=plan(self.cs,self.op,support_version='Y431-bound-world8-facets-v1')
 def test_packet_exact_sham_and_opportunity(self):
  w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'))
  pin=PacketPin.capture(q,m)
  d,s=schedule(self.mp,q,m,pin=pin,dose=.9,actual_opportunities=self.op);f=q.packet.h().reshape(2,128)
  np.testing.assert_allclose(inverse(self.mp,d,s),f,rtol=0,atol=1e-14)
  self.assertTrue(all(not a.flags.writeable for a in d));self.assertAlmostEqual(sum(a.sum() for a in d),.9)
  sham,s0=schedule(self.mp,q,m,pin=pin,dose=.9,actual_opportunities=self.op,mode='sham');self.assertEqual(s,s0)
  for a,b in zip(d,sham):np.testing.assert_allclose(a.sum(1),b.sum(1),rtol=0,atol=2e-16)
  self.assertFalse(np.allclose(inverse(self.mp,sham,s),f))
  active=self.op.copy();_,t,b=self.mp.assignments[0][0];active[t,0,b]=False
  with self.assertRaises(ValueError):schedule(self.mp,q,m,pin=pin,dose=.9,actual_opportunities=active)
  with self.assertRaises(ValueError):schedule(replace(self.mp,map_sha='f'*64),q,m,pin=pin,dose=.9,actual_opportunities=self.op)
  w2=world(37501,12);m2=Memory.acquire(w2.body,('sense',),seed=27501)
  self.assertEqual(m.generation,m2.generation)
  with self.assertRaises(ValueError):schedule(self.mp,q,m2,pin=pin,dose=.9,actual_opportunities=self.op)
  with self.assertRaises(ValueError):schedule(self.mp,q,m,pin=pin,dose=1.e-100,actual_opportunities=self.op)
  w.body.revoke(q.pins[0]);self.assertFalse(m.current())
  with self.assertRaises(ValueError):schedule(self.mp,q,m,pin=pin,dose=.9,actual_opportunities=self.op)
 def test_facet_group_constraint_and_explicit_support(self):
  mp=plan(self.cs,self.op,support_version='declared8-atleast4-v1',method='facet',min_active_facets=4)
  ticks=[set() for _ in range(mp.ticks)]
  for z,rows in enumerate(mp.assignments):
   for pos,t,b in rows:
    if pos%4<3:ticks[t].add((z,pos//4))
   for f in {p//4 for p,t,b in rows}:
    poles=[(t,b) for p,t,b in rows if p//4==f and p%4<3]
    self.assertEqual(len(poles),3);self.assertEqual(len({t for t,b in poles}),1);self.assertEqual(len({b for t,b in poles}),3)
  self.assertTrue(all(len(fs)<4 for fs in ticks))
  peak,n=vertex_peak_ratio(mp);self.assertLess(peak,1);self.assertEqual(n,90720)
  # Explicit sparse support below the declared minimum must refuse.
  x=np.zeros((2,128));x[0,self.cs[0].positions[0]]=1
  with self.assertRaises(ValueError):_schedule_values(mp,x,.9)
  with self.assertRaises(ValueError):plan(self.cs,self.op,support_version='v',method='facet',min_active_facets=2)
  # Source-free strict-constrained optimum matches relaxed exact lower bound here.
  self.assertEqual(mp.peak_raw_bound,self.mp.peak_raw_bound)
 def test_support_negative_and_ratio(self):
  x=np.zeros((2,128));x[0,0]=1
  with self.assertRaises(ValueError):_schedule_values(self.mp,x,.9)
  with self.assertRaises(ValueError):plan(self.cs,np.zeros_like(self.op),support_version='v')
  with self.assertRaises(ValueError):plan((replace(self.cs[0],gains=(0.,)*7),self.cs[1]),self.op,support_version='v')
  peak,n=vertex_peak_ratio(self.mp);self.assertEqual(n,90720);self.assertGreaterEqual(peak,1/3);self.assertLessEqual(peak,1.)
  # Arbitrarily sparse admitted supports: normalized minimax degenerates to dose.
  x=np.zeros((2,128));x[0,self.cs[0].positions[0]]=1;d,_=_schedule_values(self.mp,x,.9)
  self.assertAlmostEqual(max(sum(a.sum(1) for a in d)),.9)
if __name__=='__main__':unittest.main()
