import tempfile,unittest,hashlib
from pathlib import Path
import numpy as np
from banked_bipolar import BankedBipolar
from banked_archive import save,load,snapshot
class Archive(unittest.TestCase):
 def test_exact_continuation_and_refusal(self):
  s=BankedBipolar(5,((32,32),)*4,16);x=(1,3);y=(2,7);s.insert(x,0,9);s.replace(x,0,9,1,7);s.insert(y,0,2);s.retract(y,0,2,1);source=hashlib.sha256(b'qualified source v1').hexdigest()
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'archive';a=save(s,source,p);q=load(p,a['pin'],source);self.assertEqual(q.directory,s.directory);self.assertEqual(q.tombstones,s.tombstones);np.testing.assert_array_equal(q.scores(x),s.scores(x));self.assertEqual(q.verified(x,1),7)
   for z in(q,s):z.replace(x,1,7,2,6);z.insert(y,2,8)
   self.assertEqual(snapshot(q,source)[1],snapshot(s,source)[1]);self.assertIsNone(q.verified(x,1));
   with self.assertRaises((ValueError,FileExistsError)):save(s,source,p)
   with self.assertRaises(ValueError):load(p,a['pin'],'0'*64)
   raw=p.read_bytes();p.write_bytes(raw[:-1]);
   with self.assertRaises(ValueError):load(p,a['pin'],source)
