import tempfile,unittest,zipfile
from pathlib import Path
import cohort_archive as c
from verify_existing import verify
class T(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.a=self.p/"a.jsonl";self.b=self.p/"b.jsonl";self.z=self.p/"archive.zip";self.a.write_bytes(c.canon({"b64":"YWJj","stage":"one"}));self.b.write_bytes(c.canon({"b64":"ZGVm","stage":"two"}));c.pack([self.a,self.b],self.z)
 def tearDown(self):self.tmp.cleanup()
 def test_verify(self):
  before=list(self.p.iterdir());d=verify(self.z,"b.jsonl",self.b);self.assertEqual(d["status"],"EXACT_EXISTING_RAW_VERIFIED");self.assertFalse(d["duplicate_raw_written"]);self.assertEqual(set(before),set(self.p.iterdir()))
 def test_mismatch_same_len(self):
  self.b.write_bytes(self.b.read_bytes().replace(b"ZGVm",b"eHl6"))
  with self.assertRaises(ValueError):verify(self.z,"b.jsonl",self.b)
 def test_mismatch_size(self):
  self.b.write_bytes(b"partial")
  with self.assertRaises(ValueError):verify(self.z,"b.jsonl",self.b)
 def test_corrupt_blob(self):
  bad=self.p/"bad.zip"
  with zipfile.ZipFile(self.z)as zin,zipfile.ZipFile(bad,"w")as zout:
   for n in zin.namelist():zout.writestr(n,b"xyz"if n=="blobs/"+c.sha(b"def")else zin.read(n))
  with self.assertRaises(ValueError):verify(bad,"b.jsonl",self.b)
if __name__=="__main__":unittest.main()
