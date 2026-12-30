import unittest,copy
import torch
from run_g15b_centered_native import source_design,SEED,ARMS,POLICIES,MODES,pack
import run_g10b_native as g10b
import run_g14_context_native as g14
from test_onset_context_amplitude import ScoreFixture
from centered_apical_context import actual_contrast
from audit_g15b_centered_native import reconstruct
from onset_source import source_key
import crossed_panel as cross
class Tests(unittest.TestCase):
 def test_fresh_literal_source_inventory(self):
  z=source_design();self.assertEqual(len(z),24);self.assertEqual(len({s.raw for s,*_ in z}),24);self.assertFalse({s.raw for s,*_ in z}&{s.raw for s,*_ in g10b.source_design()});self.assertFalse({s.raw for s,*_ in z}&{s.raw for s,*_ in g14.source_design()});self.assertEqual(len({cross.required_response(s.raw)for s,*_ in z if s.split=='train'}),12);self.assertTrue(all(cross.required_response(s.raw).encode()not in s.raw for s,*_ in z));
  for s,sp,pair,g,part,q in z:
   self.assertEqual(sum(source_key(x)==source_key(s)and x.split!=s.split for x,*_ in z),1)
  self.assertEqual(SEED,3661);self.assertEqual(len(ARMS),3+len(POLICIES)*len(MODES))
 def test_independent_actual_code_receipt_reconstruction_fixture(self):
  f=ScoreFixture();ids=[1,2,3];scores=torch.tensor([.3,.1,-.2]);src=torch.eye(64)[0];stock=f._language_score_context(ids,scores,src);c=actual_contrast(f,ids,scores,src,stock);r=dict(contrast=pack(c));self.assertEqual(pack(reconstruct(r,ids,scores,stock,src)),pack(c));q=copy.deepcopy(r);q['contrast']['ids']=[2,1,3]
  with self.assertRaises(RuntimeError):reconstruct(q,ids,scores,stock,src)
if __name__=='__main__':unittest.main()
