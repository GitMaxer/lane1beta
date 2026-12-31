"""The signed native archive must not qualify on missing or fabricated rows."""
import copy,json,lzma,unittest
from hashlib import sha256
from pathlib import Path
from .analyze_signed_native import summarize

class SignedNativeAuditTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(__file__).parent;m=json.loads((p/'native_signed11303_manifest.json').read_text());parts=[]
  for item in m['parts']:
   b=(p/item['name']).read_bytes();assert len(b)==item['size'] and sha256(b).hexdigest()==item['sha256'];parts.append(b)
  z=b''.join(parts);assert sha256(z).hexdigest()==m['compressed_sha256'];raw=lzma.decompress(z);assert sha256(raw).hexdigest()==m['raw_sha256'];cls.r=json.loads(raw);cls.expected=json.loads((p/'native_signed11303_summary.json').read_text())[0]
 def test_full_archive_exact_and_order_independent(self):
  self.assertEqual(summarize(self.r),self.expected)
  r=copy.deepcopy(self.r);r['arms']=dict(reversed(list(r['arms'].items())))
  self.assertEqual(summarize(r),self.expected)
 def test_missing_arm_and_duplicate_rows_refuse(self):
  r=copy.deepcopy(self.r);del r['arms']['projected']
  with self.assertRaises(ValueError):summarize(r)
  r=copy.deepcopy(self.r);rows=r['arms']['exact']['post']['rows'];rows.append(rows[0])
  with self.assertRaises(ValueError):summarize(r)
 def test_forged_correctness_or_ticks_refuse(self):
  r=copy.deepcopy(self.r);r['arms']['exact']['post']['rows'][0]['completed_correct']=True
  with self.assertRaises(ValueError):summarize(r)
  r=copy.deepcopy(self.r);r['total_actual_ticks']+=1
  with self.assertRaises(ValueError):summarize(r)
if __name__=='__main__':unittest.main()
