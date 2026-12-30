import base64,json,tempfile,unittest,zipfile
from pathlib import Path
from cohort_archive import pack,unpack,canon
class Test(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.a=self.root/"A.jsonl";self.b=self.root/"B.jsonl";self.arc=self.root/"cohort.zip";self.out=self.root/"out";self.out.mkdir()
        r={"stage":"same","feature":{"b64":base64.b64encode(b"abcd").decode()}}
        self.a.write_bytes(canon(r)+canon({"stage":"A"}));self.b.write_bytes(canon(r)+canon({"stage":"B"}))
    def tearDown(self):self.temp.cleanup()
    def test_exact(self):
        m=pack([self.a,self.b],self.arc);self.assertEqual(m["catalog_rows"],3);self.assertEqual(m["unique_blobs"],1);self.assertEqual(m["total_refs"],2)
        self.assertEqual(unpack(self.arc,self.out),m)
        for f in (self.a,self.b):self.assertEqual(f.read_bytes(),(self.out/f.name).read_bytes())
    def test_corrupt_blob(self):
        pack([self.a,self.b],self.arc);bad=self.root/"bad.zip"
        with zipfile.ZipFile(self.arc)as z,zipfile.ZipFile(bad,"w")as w:
            for n in z.namelist():w.writestr(n,b"xxxx"if n.startswith("blobs/")else z.read(n))
        with self.assertRaises(ValueError):unpack(bad,self.out)
        self.assertEqual(list(self.out.iterdir()),[])
    def test_extra_member(self):
        pack([self.a,self.b],self.arc)
        with zipfile.ZipFile(self.arc,"a")as z:z.writestr("surprise",b"x")
        with self.assertRaises(ValueError):unpack(self.arc,self.out)
        self.assertEqual(list(self.out.iterdir()),[])
    def test_corrupt_index(self):
        pack([self.a,self.b],self.arc);bad=self.root/"bad.zip"
        with zipfile.ZipFile(self.arc)as z,zipfile.ZipFile(bad,"w")as w:
            for n in z.namelist():w.writestr(n,b"\xff"*8 if n=="runs/1.index"else z.read(n))
        with self.assertRaises(ValueError):unpack(bad,self.out)
        self.assertEqual(list(self.out.iterdir()),[])
    def test_noncanonical(self):
        self.a.write_bytes(b'{"x": 1}\n')
        with self.assertRaises(ValueError):pack([self.a,self.b],self.arc)
        self.assertFalse(self.arc.exists())
if __name__=="__main__":unittest.main()
