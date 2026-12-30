import copy,json,sys,unittest
from pathlib import Path
import numpy as np
from audit_geometry import arr,cosine,jaccard,overlap
raw=Path(sys.argv.pop(1))
with raw.open()as f:
 r=next(z for l in f if (z:=json.loads(l))['stage']=='event_admission_write')
class T(unittest.TestCase):
 def test_actual_same_row(self):
  q=arr(r['actual_q']);p=arr(r['actual_pole_after']);self.assertTrue(np.array_equal(q,p));self.assertAlmostEqual(cosine(q,p),1)
 def test_tampered_tensor_rejected(self):
  a=dict(r['actual_q'],sha256='0'*64)
  with self.assertRaises(RuntimeError):arr(a)
 def test_overlap_density(self):
  a=np.array([1,1,1,0,0,0]);b=np.array([1,0,1,1,1,0]);self.assertEqual(jaccard(a,b),.4);n,z=overlap(a,b);self.assertEqual(n,2);self.assertEqual(z,0.)
if __name__=='__main__':unittest.main()
