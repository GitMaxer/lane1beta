import json,unittest,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .state_audit import audit as state_audit
from .priority_audit import audit as priority_audit
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(__file__).parent;cls.states=[json.loads((p/n).read_text()) for n in ('state_27513_retry.json','state_27517.json')]
  q=Path(os.environ.get('Y443_PRIORITY_ARCHIVE',str(p/'priority_27517.json')));cls.priority=None
  if q.is_file():
   raw=q.read_bytes();assert sha256(raw).hexdigest()=='4a48a08f98980a8bcd12bd5c66e9180fd6ac2b2e0d77a17d541fab0e183e32e4';cls.priority=json.loads(raw)
 def test_state(self):
  x=state_audit(self.states);self.assertEqual(len(x),2);self.assertTrue(all(r['acute_swap_sufficiency'] is False for r in x));self.assertEqual(sum(r['training_ticks']+r['inference_ticks'] for r in x),208)
 def test_state_tamper(self):
  x=deepcopy(self.states);x[0]['swaps']['B_weights_A_phys']['receiver_clock'][0]+=1
  with self.assertRaises(AssertionError):state_audit(x)
 def test_priority(self):
  if self.priority is None:self.skipTest('Y443 exact external priority capture; set Y443_PRIORITY_ARCHIVE')
  x=priority_audit(self.priority);s=x['priority'];self.assertEqual(s['admitted'],12);self.assertEqual(s['refused'],4);self.assertEqual(s['identical_masks'],12);self.assertEqual(s['admitted_source_support'],0);self.assertTrue(all(r['matched_ampa'] and r['matched_tonic'] for r in x['within_source_matches']))
 def test_grid_corruption(self):
  if self.priority is None:self.skipTest('Y443 exact external priority capture; set Y443_PRIORITY_ARCHIVE')
  x=deepcopy(self.priority);a=next(r for r in x['read']['B'] if r['arm']=='priority_field');p=next(iter(a['rows'][0]['pyramidal'].values()));p['local']['candidates'][0]['current_q'][0]+=1
  with self.assertRaises(AssertionError):priority_audit(x)
 def test_decoder_clock_corruption(self):
  if self.priority is None:self.skipTest('Y443 exact external priority capture; set Y443_PRIORITY_ARCHIVE')
  x=deepcopy(self.priority);x['read']['B'][0]['decoder_first_tick']['tick']+=1
  with self.assertRaises(AssertionError):priority_audit(x)
if __name__=='__main__':unittest.main()
