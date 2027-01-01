import json,unittest,copy,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest,unpack
from . import prescreen as ps
class Arithmetic(unittest.TestCase):
 def test_exact_and_zero_prediction_not_actual_refusal(self):
  q=np.asarray([1/2**22,7/2**22,0,0],'f4');a=np.zeros((1,4),'f4');x=ps.arithmetic(pack(a),pack(q));self.assertEqual(x['predicted_status'],'exact');self.assertEqual(x['radius'],16);self.assertFalse(x['actual_original_numeric_refusal']);self.assertFalse(x['actual_original_stock_observed']);self.assertFalse(x['physical_authority']);self.assertFalse(x['skip_original_probe_authority']);a[0,:2]=2**30;y=ps.arithmetic(pack(a),pack(q));self.assertEqual(y['predicted_status'],'numeric_refusal');self.assertFalse(y['actual_original_numeric_refusal']);self.assertEqual(tuple(y['predicted_mass']),(0,1));self.assertFalse(y['skip_original_probe_authority'])
 def test_invalid_finite_or_scope_arithmetic_refusal(self):
  with self.assertRaises(ValueError):ps.arithmetic(pack(np.array([np.nan],'f4')),pack(np.array([1.],'f4')))
  with self.assertRaises(ValueError):ps.arithmetic(pack(np.array([0.],'f8')),pack(np.array([1.],'f4')))
  with self.assertRaises(ValueError):ps.arithmetic(pack(np.array([0.],'f4')),pack(np.array([0.],'f4')))
  with self.assertRaises(ValueError):ps.arithmetic(pack(np.array([0.,0.],'f4')),pack(np.array([1.],'f4')))
ARCH=Path(os.environ.get('Y626_ARCHIVE','zap_four_zone_raw/y611/28671.json'))
@unittest.skipUnless(ARCH.exists(),'actual archive remains local')
class Archive(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  from experiments.knowledge_core_unification.yellow.y621.lock import reconstruct
  a=json.loads(ARCH.read_text());q,m,tt,l,p,s,cc,mp,tonic,row,prior=reconstruct(a);cls.args=(q,m,l,tt,p,s,cc,mp,row['current'],tuple(row['safe']),row['panel'],row['nomination'],row['shadow']);cls.a=a;cls.row=row
 def test_actual_fixed_numeric_prediction_and_separate_stock_observation(self):
  b,w=ps.screen(*self.args,self.a['trees']);self.assertIsNotNone(b);self.assertEqual(w['arithmetic']['predicted_status'],'numeric_refusal');self.assertFalse(w['actual_original_stock_observed']);self.assertFalse(w['actual_original_numeric_refusal']);r=ps.observed_match(*self.args,self.row['stock_probe'],self.a['trees'],w);self.assertTrue(r['actual_original_stock_observed']);self.assertTrue(r['actual_original_numeric_refusal']);self.assertTrue(r['exact_pre_application_match']);self.assertTrue(r['exact_predicted_delivery_match']);self.assertFalse(r['skip_original_probe_authority'])
 def test_stale_root_or_positive_shadow_rejects(self):
  x=list(self.args);x[8]=dict(x[8],root_sha='0'*64)
  with self.assertRaises(ValueError):ps.screen(*x,self.a['trees'])
  x=list(self.args);x[12]=copy.deepcopy(x[12]);x[12]['raw']['actual_tonic_units']=1;x[12]['sha']=digest(x[12]['raw'])
  with self.assertRaises(ValueError):ps.screen(*x,self.a['trees'])
 def test_synthetic_missing_shadow_base_never_inferred(self):
  x=list(self.args);x[12]=copy.deepcopy(x[12]);z=self.row['nomination']['selected']['zone'];x[12]['raw']['branch_rows'][z]=None;x[12]['raw']['receipt']['deliveries'][z]=None;x[12]['sha']=digest(x[12]['raw'])
  # Explicit synthetic missing-branch test isolates no-base refusal;
  # actual native raw replay is mandatory on real evidence, not bypassed.
  with patch.object(ps,'replay',return_value=(None,0,0)):
   b,w=ps.screen(*x,self.a['trees'])
  self.assertIsNone(b);self.assertEqual(w['status'],'missing_actual_shadow_dendrite_base_refusal');self.assertFalse(w['actual_original_numeric_refusal']);self.assertFalse(w['skip_original_probe_authority'])
 def test_synthetic_later_base_mismatch_refuses_match(self):
  b,w=ps.screen(*self.args,self.a['trees']);stock=copy.deepcopy(self.row['stock_probe']);z=self.row['nomination']['selected']['zone'];a=unpack(stock['raw']['branch_rows'][z]['raw_input']).copy();a.flat[0]=np.nextafter(a.flat[0],np.float32(np.inf));stock['raw']['branch_rows'][z]['raw_input']=pack(a);stock['sha']=digest(stock['raw'])
  with patch.object(ps,'replay',return_value=(None,0,0)):
   r=ps.observed_match(*self.args,stock,self.a['trees'],w)
  self.assertFalse(r['exact_pre_application_match']);self.assertFalse(r['exact_predicted_delivery_match']);self.assertFalse(r['physical_authority']);self.assertFalse(r['skip_original_probe_authority'])
if __name__=='__main__':unittest.main()
