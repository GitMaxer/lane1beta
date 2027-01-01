import json,unittest,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .audit import audit
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(os.environ.get('Y454_RAW_DIRECTORY',str(Path(__file__).parent)));pins={'actual_27541.json': '01a72fdedfb0845665d7565a73a25ed6b83ec7530ef73550e8cd465e456a50b0', 'actual_27539.json': 'eaac6e5a639a412f02652dbad6d14dda27200800b72511750d8ed3d9e920d275', 'actual_27537.json': '5409fedb82b189d7dd2b8dfebdf76003a589dca668f230e69cbb5df0a2ba4838', 'actual_27533.json': '95c962b19b81347f8c0cb2c0cea615c4a05955c05e20c3d239401f459bdd474b'};cls.docs=[]
  for n in ('actual_27533.json','actual_27537.json','actual_27539.json','actual_27541.json'):
   q=p/n
   if not q.is_file():raise unittest.SkipTest('Y454 exact raw archive external; set Y454_RAW_DIRECTORY')
   raw=q.read_bytes();assert sha256(raw).hexdigest()==pins[n];cls.docs.append(json.loads(raw))
 def test_actual(self):
  a,b,*_=[audit(d) for d in self.docs];self.assertEqual(a['ca3_poles'],[1,2]);self.assertEqual(a['target_status'],'content_margin_refused');self.assertEqual(b['direct_status'],'new_fit_complete');self.assertTrue(all(r['correct'] for r in b['fit']['direct_content']));self.assertTrue(b['held']['direct_margin'][0]['correct']);self.assertFalse(b['held']['direct_margin'][1]['correct']);self.assertTrue(b['source_pair']['direct_margin']['distinct'])
 def test_all(self):
  rows=[audit(d) for d in self.docs];self.assertEqual(len(rows),4);self.assertEqual(sum(r['held']['protected'][0]['correct'] for r in rows),4);self.assertEqual(sum(r['held']['protected'][1]['correct'] for r in rows),0);self.assertTrue(all(r['fit_held_geometry']['B']['l2']>2*r['fit_held_geometry']['A']['l2'] for r in rows))
 def test_candidate_pin(self):
  x=deepcopy(self.docs[1]);x['seal']['direct_sha']='0'*64
  with self.assertRaises(AssertionError):audit(x)
 def test_frozen_budget(self):
  x=deepcopy(self.docs[1]);x['direct_steps'][0]['displacement_from_A']=100
  with self.assertRaises(AssertionError):audit(x)
if __name__=='__main__':unittest.main()
