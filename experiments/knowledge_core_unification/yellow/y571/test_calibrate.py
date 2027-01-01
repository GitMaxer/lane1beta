import unittest,copy,math
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest
from experiments.knowledge_core_unification.yellow.y571.calibrate import *
def fake(owner=1,j=0,spikes=(4,1),amps=(2,-1)):
 """Synthetic algebra only, not a native connector."""
 ws=[];es=[];os=[];target=2;t=j+11
 for i in range(2):
  w=np.ones((1,1,32,32),dtype=np.float32);idx=np.zeros((1,1),dtype=np.int64)
  ws.append(dict(edge=(i,target),indices=pack(idx),weights=pack(w),block=32,n_pre=32,n_post=32))
  e=np.zeros((1,32),dtype=np.float32);e[0,:spikes[i]]=1;ep=pack(e);es.append(ep)
  out=np.zeros_like(e);out[0,0]=amps[i];out[0,1]=-amps[i];op=pack(out)
  os.append(dict(edge=(i,target),tick=[t,t],gain=1.,input=ep,raw=op,delivered=op))
 p=prepare(owner,digest([owner,j]),t,target,ws,es,digest([owner,'scope']))
 total=np.asarray([[amps[0]+amps[1],-amps[0]-amps[1]]+[0]*30],dtype=np.float32)
 return p,observe(p,os,total),ws,es,os,total
class Tests(unittest.TestCase):
 def test_source_free_exact_share_and_cancellation(self):
  p,o,*_=fake();self.assertEqual(predictions(p,1.,'frob'),[43690,21846]);self.assertEqual(sum(predictions(p,1.,'count')),Q);self.assertEqual(F(*o['cancellation']),F(2,3));self.assertFalse(o['physical_authority'])
  self.assertEqual(predictions(p,1.,'uniform'),[32768,32768])
 def test_support_zeros_distinct(self):
  p,o,*_=fake(spikes=(1,0),amps=(1,0));self.assertEqual(predictions(p,1.,'frob'),[Q,0]);m=metrics([(p,o)],1.,'frob');self.assertEqual(m['single'],1);self.assertEqual(m['double'],0)
  p,o,*_=fake(spikes=(0,0),amps=(0,0));self.assertEqual(predictions(p,1.,'frob'),[0,0]);self.assertIsNone(o['cancellation'])
 def test_duplicate_structural_signed_blocks_cancel(self):
  w=np.ones((1,2,32,32),dtype=np.float32);w[0,1]*=-1
  self.assertEqual(structural_norm(dict(indices=pack(np.zeros((1,2),dtype=np.int64)),weights=pack(w),block=32,n_pre=32,n_post=32)),0.)
 def test_bad_output_scope_and_missing_rejected(self):
  p,o,w,e,r,total=fake();bad=copy.deepcopy(r);bad[0]['gain']=.5
  with self.assertRaises(ValueError):observe(p,bad,total)
  with self.assertRaises(ValueError):observe(p,r[:-1],total)
  with self.assertRaises(ValueError):observe(p,r,total+1)
  bad=copy.deepcopy(r);bad[0]['tick']=[12,12]
  with self.assertRaises(ValueError):observe(p,bad,total)
  bad=copy.deepcopy(o);bad['pre_sha']='a'*64;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):label(p,bad)
 def test_cal_seal_owner_disjoint_and_no_held_tuning(self):
  ca=[fake(i,j)[:2] for i in range(8) for j in range(3)];he=[fake(i,j)[:2] for i in range(8,16) for j in range(3)]
  seal=fit_cal(ca,range(8));self.assertTrue(verify_fit_cal(seal,ca,range(8)));self.assertEqual(seal['temperature'],1.);r=evaluate_held(seal,he,range(8,16));self.assertEqual(r['status'],'observed_transport_only')
  with self.assertRaises(ValueError):evaluate_held(seal,he,range(7,15))
  bad=copy.deepcopy(seal);bad['temperature']=.5;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):verify_fit_cal(bad,ca,range(8))
 def test_no_cherry_pick_or_duplicate(self):
  rows=[fake(i,j)[:2] for i in range(8) for j in range(3) if i!=7];seal=fit_cal(rows,range(8));self.assertIsNone(seal['temperature']);self.assertEqual(seal['cal_gate']['attempts'][7],0)
  with self.assertRaises(ValueError):fit_cal(rows+[rows[0]],range(8))
 def test_label_separated_from_prediction(self):
  p,o,*_=fake();p2,o2,*_=fake(amps=(1,-5));self.assertEqual(p,p2);self.assertNotEqual(o,o2);self.assertEqual(predictions(p,1.,'frob'),predictions(p2,1.,'frob'))
if __name__=='__main__':unittest.main()
