import copy,unittest
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y574.edge import select,current_raw,action_sha,check_action,represented,paired
from experiments.knowledge_core_unification.yellow.y485.online import pack,pair

def row(e,a,unsafe=None):
 c=dict(tick=1,phase='awake',atp=[.9]*4,ado=[.1]*4,global_ado=.1)
 if unsafe is not None:c['atp'][unsafe]=.2
 x=pack(np.asarray(a,dtype='f4'));return dict(edge=e,tick=(1,1),input=x,raw=x,delivered=x,gain=1.,chemistry=c,mode='native',weight_sha='a'*64)
class Edge(unittest.TestCase):
 def test_target_caps_safe(self):
  a=row((0,1),[-2,2]);b=row((2,1),[-8,8]);c=row((3,1),[10,12]);d=row((1,2),[-5,5]);e=row((3,1),[-4,4],unsafe=3)
  s=dict(edges=[a,b,c,d,e]);x=select(s,(1,),F(32));self.assertEqual(x['edge'],(2,1));self.assertEqual(F(*x['cost']),F(8));self.assertEqual(select(s,(1,),F(3))['edge'],(0,1));self.assertIsNone(select(s,(0,),F(32)));self.assertIsNone(select(s,(1,),F(1)))
 def test_receipt_mutation(self):
  r=row((0,1),[-2,2]);s=dict(edges=[r]);a=select(s,(1,),F(32));self.assertTrue(check_action(a,s,(1,),F(32)));np.testing.assert_equal(current_raw(r,a),[-3,3]);self.assertNotEqual(action_sha({'sha':'a'*64},None),action_sha({'sha':'a'*64},a))
  t=copy.deepcopy(r);t['tick']=(2,2)
  with self.assertRaises(AssertionError):current_raw(t,a)
  with self.assertRaises(ValueError):check_action(a,s,(0,),F(32))
 def test_zero_and_sign(self):
  self.assertIsNone(select(dict(edges=[row((0,1),[0,0])]),(1,),F(32)))
  x,c=represented(np.array([-1.,0.,1.],dtype='f4'));np.testing.assert_equal(x,[-1.5,0,1.5]);self.assertEqual(c,F(1))
 def test_pair_exact_branch_gate(self):
  rr=row((0,1),[-1,1]);aa=copy.deepcopy(rr);aa.update(gain=1.5,delivered=pack(np.array([-1.5,1.5],dtype='f4')))
  p=dict(receipt=dict(decision={'sha':'a'},frame={'active':[1,2]},deliveries=[None,{'test':1},None,None]),edge=dict(previous={},weights='a',broadcast=None,edges=[rr]),local_rows=[None,{'chemistry':rr['chemistry']},None,None]);q=copy.deepcopy(p);q['edge']['edges']=[aa];self.assertTrue(paired(p,q,[1])['matched']);q['receipt']['deliveries'][1]['test']=2;self.assertFalse(paired(p,q,[1])['matched'])
if __name__=='__main__':unittest.main()
