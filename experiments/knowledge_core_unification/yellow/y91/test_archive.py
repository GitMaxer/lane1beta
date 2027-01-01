import tempfile,unittest
from pathlib import Path
from archive_run import archive,restore
import cohort_archive as c
class T(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.raw=self.p/"raw.jsonl";self.out=self.p/"out";self.out.mkdir();self.raw.write_bytes(b"".join(c.canon(dict(stage="x",b64="YQ==",i=i))for i in range(10)))
 def tearDown(self):self.tmp.cleanup()
 def test_small(self):
  m=archive(self.raw,self.out);self.assertEqual(len(m["segments"]),1);dst=self.p/"restore.jsonl";restore(self.out/"raw.native.parts.json",self.out/"raw.archive.json",dst);self.assertEqual(dst.read_bytes(),self.raw.read_bytes())
 def test_segment(self):
  m=archive(self.raw,self.out,limit=100);self.assertGreater(len(m["segments"]),1);dst=self.p/"restore.jsonl";restore(self.out/"raw.native.parts.json",self.out/"raw.archive.json",dst);self.assertEqual(dst.read_bytes(),self.raw.read_bytes())
 def test_existing(self):
  archive(self.raw,self.out)
  with self.assertRaises(ValueError):archive(self.raw,self.out)
 def test_record_limit(self):
  with self.assertRaises(ValueError):archive(self.raw,self.out,limit=8)
  self.assertEqual(list(self.out.iterdir()),[])
if __name__=="__main__":unittest.main()
