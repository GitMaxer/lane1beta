import unittest
from types import SimpleNamespace
import numpy as np
from model32 import N,identity,predict
from policy36 import choose_step,FLOOR
from source36 import *
from source35 import maskfield
from cover35 import ALL,Masks
from pairs32 import read_pair
class Tests(unittest.TestCase):
 def test_actual_predicted_separation_only_selects_available(self):
  before=distinct(np.random.default_rng(809001),3);after=maskfield(uniform(),31);pair=SimpleNamespace(before=before,after=after);a=tuple((1,j) for j in range(5,N));model0=identity();model1=identity();model1=dict(model1,parts=tuple(dict(p,blocks=((p['out']+3)%N,)) for p in model1['parts']));models=(model0,model1,model1);current=dict(preferred=None,pairs=(dict(types=(0,1),status='no_direct_winner'),));plan=choose_step(pair,(0,1),models,a,4,'worst',current,1);p,q=predict(model0,before),predict(model1,before);sep={j:round(float(np.mean((p[j]-q[j])**2)),12) for _,j in a};best=max(sep,key=lambda j:(sep[j],-j));self.assertGreaterEqual(sep[best],FLOOR);self.assertEqual(plan['actions'],((1,best),));self.assertFalse(plan['source_authority']);self.assertEqual(choose_step(pair,(0,1),models,(),4,'worst',current,1)['actions'],())
 def test_no_spurious_informative_output(self):
  x=uniform();p=SimpleNamespace(before=x,after=maskfield(x,31));m=identity();r=choose_step(p,(0,1),(m,m),((1,5),(1,6),(1,7)),4,'worst',dict(preferred=None,pairs=(dict(types=(0,1),status='no_direct_winner'),)),1);self.assertEqual(r['status'],'no_informative_available_prediction');self.assertEqual(r['actions'],())
 def test_fresh_actual_weak_and_initial_occlusion(self):
  WORLDS36[80901]=(256,4,'persistent','all');w,o=build36(80901);row=w['panel'][0];p,status=read_pair(w['body'],row['measurement']);self.assertEqual(status,'observed');self.assertEqual((len(p.before.rows),len(p.after.rows)),(8,5));offer=o.offer(row['event']);self.assertEqual(len(offer.available),3);self.assertRaises(ValueError,o.offer,w['panel'][-1]['event']);self.assertEqual(w['panel'][-1]['variant'],'weak')
if __name__=='__main__':unittest.main()
