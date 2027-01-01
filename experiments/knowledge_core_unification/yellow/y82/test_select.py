import tempfile,unittest,zipfile,json
from pathlib import Path
import cohort_archive as c
from select_run import extract
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
  self.a=self.p/"a.jsonl";self.b=self.p/"b.jsonl";self.z=self.p/"archive.zip";self.a.write_bytes(c.canon({"b64":"YWJj","stage":"one"}));self.b.write_bytes(c.canon({"b64":"ZGVm","stage":"two"}));c.pack([self.a,self.b],self.z)
 def tearDown(self):self.tmp.cleanup()
 def test_exact(self):
  out=self.p/"selected.jsonl";d=extract(self.z,"b.jsonl",out);self.assertEqual(out.read_bytes(),self.b.read_bytes());self.assertFalse(d["full_cohort_validated"])
 def test_existing(self):
  with self.assertRaises(ValueError):extract(self.z,"b.jsonl",self.a)
 def test_invalid_name(self):
  with self.assertRaises(ValueError):extract(self.z,"../b.jsonl",self.p/"selected.jsonl")
 def test_bad_selected_blob(self):
  bad=self.p/"bad.zip"
  with zipfile.ZipFile(self.z)as zin,zipfile.ZipFile(bad,"w")as zout:
   for n in zin.namelist():zout.writestr(n,b"xyz"if n=="blobs/"+c.sha(b"def")else zin.read(n))
  out=self.p/"selected.jsonl"
  with self.assertRaises(ValueError):extract(bad,"b.jsonl",out)
  self.assertFalse(out.exists())
if __name__=="__main__":unittest.main()
