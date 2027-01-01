import json,unittest,os
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from .audit import audit
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  path=Path(os.environ.get('Y434_PANEL_ARCHIVE',str(Path(__file__).with_name('panel_ab.json'))))
  if not path.is_file():raise unittest.SkipTest('Y434 exact raw capture external; set Y434_PANEL_ARCHIVE')
  raw=path.read_bytes();assert sha256(raw).hexdigest()=='16648ab89d7bf39c42139d0ca9d0bfd880e9d68de88cb83e63397a2566e134cd'
  cls.data=json.loads(raw)
 def test_actual(self):
  x=audit(self.data);self.assertEqual(x['anchors']['A']['targets'],[[None,None],[None,None]])
  self.assertEqual(x['anchors']['B']['targets'],[[3,2],[3,10]])
  self.assertEqual(x['comparator']['B']['admitted'],12);self.assertEqual(x['comparator']['B']['refused'],4);self.assertEqual(x['comparator']['B']['max_count_error'],0)
  self.assertEqual(sum(r['correct'] for r in x['stages']['B']['arms'].values()),0)
 def test_changed_anchor(self):
  x=deepcopy(self.data);x['anchors']['B']['targets'][0][0]=4
  with self.assertRaises(AssertionError):audit(x)
 def test_changed_target_and_pin(self):
  x=deepcopy(self.data);r=x['read']['B'][3];r['anchor_receipt_sha']='0'*64
  with self.assertRaises(AssertionError):audit(x)
  x=deepcopy(self.data);r=x['read']['B'][3];p=next(iter(r['rows'][0]['pyramidal'].values()));p['local']['anchor_target']=127
  with self.assertRaises(AssertionError):audit(x)
if __name__=='__main__':unittest.main()
