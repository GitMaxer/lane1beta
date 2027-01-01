import json,unittest
from pathlib import Path
from copy import deepcopy
from .audit import audit
from .feature_audit import audit as feature_audit
from .weights import _masked
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(__file__).parent;cls.docs=[json.loads((p/n).read_text()) for n in ('weights_27519.json','weights_27523.json','projector_27523.json','projector_27519_features_retry.json')]
 def test_actual(self):
  x=audit(self.docs);self.assertEqual(len(x),4);self.assertTrue(all(r['output_swap_exact'] for r in x));self.assertEqual(sum(r['training_ticks']+r['inference_ticks'] for r in x),416)
  self.assertEqual({r['seed'] for r in x if r['matrix_scope']=='projector_only'},{27519,27523})
  for r in x:
   names=r['raw_margins'];a=names['A_native'][0]['decisions'][0]['raw_eos']['eos_margin'];b=names['B_native'][0]['decisions'][0]['raw_eos']['eos_margin'];self.assertLess(a,0);self.assertGreater(b,0)
 def test_receipt_tamper(self):
  x=deepcopy(self.docs);x[0]['swaps']['B_rest_A_sll']['token_sha']='0'*64
  with self.assertRaises(AssertionError):audit(x)
  x=deepcopy(self.docs);x[2]['swaps']['B_rest_A_projector']['selected_fields']=['temporal_encoder']
  with self.assertRaises(AssertionError):audit(x)
 def test_features(self):
  x=feature_audit(self.docs[-1]);self.assertEqual(x['rows'],12);self.assertEqual(x['acquired_old_content'],1);self.assertEqual(x['acquired_old_eos'],1);self.assertEqual(x['counterfactual_old_content'],1);self.assertEqual(x['counterfactual_old_eos'],1);self.assertEqual(x['failed_control'],8)
 def test_feature_tamper(self):
  x=deepcopy(self.docs[-1]);x['evaluations']['A_native']['actual_decoder_rows'][0]['decoder_input']['sha']='0'*64
  with self.assertRaises(AssertionError):feature_audit(x)
 def test_mask(self):self.assertEqual(_masked({'a':{'b':1,'c':2}},[('a','b')]),{'a':{'b':None,'c':2}})
if __name__=='__main__':unittest.main()
