import copy,json,tempfile,unittest,hashlib
from pathlib import Path
import verify_cycle as v
class TestCycle(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.m=v.read_manifest(v.HERE/'CYCLE_MANIFEST.json');cls.root=v.HERE.parent
 def test_reference(self):
  z=v.verify(self.root,self.m);self.assertEqual(z['totals'],dict(physical_ticks=36456,sll_updates=3176,native_free_calls=2296));self.assertFalse(z['gates']['production_release'])
 def test_serial_rerun(self):self.assertEqual(v.verify_test_log(v.HERE/'serial_tests.log',self.m),123)
 def reject(self,fn):
  m=copy.deepcopy(self.m);fn(m)
  with self.assertRaises(ValueError):v.verify(self.root,m)
 def test_fraudulent_release(self):self.reject(lambda m:m.update(production_release=True))
 def test_hash_tamper(self):self.reject(lambda m:m['files'][0].update(sha256='0'*64))
 def test_total_tamper(self):self.reject(lambda m:m['total'].update(physical_ticks=1))
 def test_missing_wave(self):self.reject(lambda m:m['files'].pop())
 def test_path_escape(self):self.reject(lambda m:m['files'][0].update(path='../raw.json'))
 def test_per_arm_count(self):
  m=copy.deepcopy(self.m);m['files'][0]['sll_updates']+=1
  with self.assertRaises(ValueError):v.verify(self.root,m)
 def test_missing_test_receipt(self):
  m=copy.deepcopy(self.m);data=(v.HERE/'serial_tests.log').read_text().replace('=== P17 ===','=== P18 ===').encode()
  m['serial_test_log_sha256']=hashlib.sha256(data).hexdigest()
  with tempfile.TemporaryDirectory()as q:
   p=Path(q)/'log';p.write_bytes(data)
   with self.assertRaises(ValueError):v.verify_test_log(p,m)
