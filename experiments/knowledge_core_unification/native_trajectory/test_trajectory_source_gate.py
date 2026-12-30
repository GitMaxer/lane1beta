"""Pure source-conditioned trajectory validity; no archive or replay."""
import unittest
from dataclasses import replace
import numpy as np
from trajectory import Episode,Plasticity,Bank,digest
P=(("stamped","filed","sealed"),("filed","sealed","stamped"))

def fixture(reverse_second=False):
    items=[]
    for t in range(3):
        for g in range(2):
            for r,role in enumerate(("giver","receiver")):
                for a,path in enumerate(P):
                    for j in range(2):
                        key=f"{t}:{g}:{r}:{a}:{j}"
                        x=np.zeros((5,12));x[0,2]=.05*(2*j-1);x[0,3]=.1*(2*r-1)
                        for i in range(4):
                            delta=np.zeros(12);delta[0]=(2*a-1)*(.18+.02*i)*( -1 if reverse_second and g else 1)
                            delta[1]=.03*(2*r-1)
                            x[i+1]=x[i]+delta
                        items.append(Episode("synthetic-fixture",digest(["doc",key]),digest(["source",key]),(f"entity{2*g}",f"entity{2*g+1}"),role,path,t,(1,2,3,4,5),x))
    return tuple(items)
class SourceValidity(unittest.TestCase):
 def test_rejected_group_shadow_not_disjoint(self):
  ep=fixture(True);g=sorted({e.group for e in ep});by=lambda t,i:tuple(e for e in ep if e.template==t and e.group==g[i]);b=Plasticity(by(0,0),by(1,0));before=b.bank
  self.assertFalse(b.update(by(0,1),by(1,1))['promoted']);self.assertIs(b.bank,before);self.assertEqual(b.version,0)
  with self.assertRaisesRegex(ValueError,'entity hold leakage'):b.hold(by(2,1),disjoint_entities=True)
  h=b.hold(by(2,1));self.assertEqual(h['coverage'],0.);self.assertGreater(h['metrics']['source']['roll'],h['effective']['roll']);self.assertEqual(h['effective']['roll'],h['metrics']['persistence']['roll'])
 def test_joint_calibration_slot_gate(self):
  ep=fixture();g=sorted({e.group for e in ep})[0];f=tuple(e for e in ep if e.template==0 and e.group==g);c=tuple(e for e in ep if e.template==1 and e.group==g and not(e.role=='giver'and e.path==P[1]));h=tuple(e for e in ep if e.template==2 and e.group==g and e.role=='giver'and e.path==P[1]);b=Plasticity(f,c);self.assertTrue(b.accepted)
  result=b.hold(h);self.assertEqual(result['coverage'],0.);self.assertEqual(result['effective']['roll'],result['metrics']['persistence']['roll']);self.assertLess(result['metrics']['source']['roll'],result['metrics']['persistence']['roll'])
  known=tuple(e for e in ep if e.template==2 and e.group==g and e.role=='giver'and e.path==P[0]);self.assertEqual(b.hold(known)['coverage'],1.)
 def test_complete_known_positive_and_recursive_initial_only(self):
  ep=fixture();f=tuple(e for e in ep if e.template==0);c=tuple(e for e in ep if e.template==1);h=tuple(e for e in ep if e.template==2);b=Plasticity(f,c);self.assertTrue(b.accepted);z=b.hold(h);self.assertEqual(z['coverage'],1.);self.assertLess(z['effective']['roll'],.5*z['metrics']['persistence']['roll'])
  e=h[0];one,roll=b.bank.predict(e,'source');x=e.state.copy();x[1:]+=5;one2,roll2=b.bank.predict(replace(e,state=x),'source');np.testing.assert_array_equal(roll,roll2);self.assertGreater(np.linalg.norm(one-one2),0)
 def test_consistent_update_and_disjoint_before_exposure(self):
  ep=fixture();g=sorted({e.group for e in ep});by=lambda t,i:tuple(e for e in ep if e.template==t and e.group==g[i]);b=Plasticity(by(0,0),by(1,0));h=b.hold(by(2,1),disjoint_entities=True);self.assertEqual(h['coverage'],0.)
  self.assertTrue(b.update(by(0,1),by(1,1))['promoted']);self.assertEqual(b.hold(by(2,0)+by(2,1))['coverage'],1.)
  with self.assertRaisesRegex(ValueError,'entity hold leakage'):b.hold(by(2,1),disjoint_entities=True)
if __name__=='__main__':unittest.main()
