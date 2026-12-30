import unittest
import numpy as np
import torch
from native_rehearsal_capture import freeze,decode_array
from verify_native_rehearsal import verify
from native_flat_scope import t_sha
class Frozen(unittest.TestCase):
 def test_full_native_cardinality_math_no_mutation(self):
  rng=np.random.default_rng(42);w=torch.from_numpy(rng.normal(0,.01,(5,50257)).astype(np.float32));before=t_sha(w);r={};pins={};contexts={}
  for i in range(8):
   sid='s'+str(i);r[sid]=[];pins[sid]=format(i,'064x');contexts[sid]=i%2
   for j in range(2):
    x=torch.from_numpy(rng.normal(size=5).astype(np.float32));c=np.sort(rng.choice(50257,8,replace=False));d=rng.normal(0,.001,(5,8));r[sid].append(dict(feature=x,feature_sha=t_sha(x),target_col=100+i if j==0 else 50256,columns=c,delta=d,before_W=before,after_W=before,local_receipt_sha='1'*64,applied_norm=float(np.linalg.norm(d))))
  z=freeze(w,r,pins,contexts,9501);self.assertEqual(before,t_sha(w));self.assertFalse(z['execution_permitted']);self.assertEqual(len(z['full']['chosen']),4);self.assertEqual(len(z['shortlist']['chosen']),4);self.assertEqual(len(z['source_deltas']),8);self.assertTrue(verify(z)['verified']);self.assertEqual(sum(contexts[s]==0 for s in z['full']['chosen']),2)
  r['s0']=r['s0'][:1];z=freeze(w,r,pins,contexts,9501);self.assertEqual(z['missing_STOP'],['s0']);self.assertIn('s0',z['probe_positions']);self.assertNotIn('s0',z['eligible_sources']);self.assertNotIn('s0',z['full']['chosen']);self.assertEqual(len(z['full']['before']),15);self.assertTrue(verify(z)['verified']);r['s0'][0]['feature_sha']='bad'
  with self.assertRaises(RuntimeError):freeze(w,r,pins,contexts,9501)
