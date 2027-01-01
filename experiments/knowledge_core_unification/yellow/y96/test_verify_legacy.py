import unittest,tempfile,zipfile
from pathlib import Path
from verify_legacy import verify,c
class T(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.raw=self.p/"raw.jsonl";self.z=self.p/"pack.zip";self.raw.write_bytes(c.canon({"stage":"source","b64":"YWJj"}));c.pack(self.raw,self.z)
 def tearDown(self):self.tmp.cleanup()
 def test_exact(self):self.assertTrue(verify(self.z,self.raw)["full_archive_validated"])
 def test_corrupt_raw(self):
  self.raw.write_bytes(self.raw.read_bytes().replace(b"YWJj",b"ZGVm"))
  with self.assertRaises(ValueError):verify(self.z,self.raw)
 def test_corrupt_blob(self):
  p=self.p/"bad.zip"
  with zipfile.ZipFile(self.z)as zin,zipfile.ZipFile(p,"w")as zout:
   for n in zin.namelist():zout.writestr(n,b"xyz"if n.startswith("blobs/")else zin.read(n))
  with self.assertRaises(ValueError):verify(p,self.raw)
if __name__=="__main__":unittest.main()
