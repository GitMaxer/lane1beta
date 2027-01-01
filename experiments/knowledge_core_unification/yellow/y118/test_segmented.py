import hashlib,io,json,tempfile,unittest,zipfile
from pathlib import Path
from segmented_zip import VerifiedParts
def fixture(root):
 b=io.BytesIO()
 with zipfile.ZipFile(b,"w",compression=zipfile.ZIP_DEFLATED)as z:z.writestr("a",b"abcdef"*1000);z.writestr("b",b"1234"*320)
 data=b.getvalue();parts=[]
 for i,lo in enumerate(range(0,len(data),31)):
  q=data[lo:lo+31];name=f"p{i}";(root/name).write_bytes(q);parts.append(dict(file=name,size=len(q),sha256=hashlib.sha256(q).hexdigest()))
 m=root/"m.json";m.write_text(json.dumps(dict(format="y23-native-zip-parts-v1",packed_size=len(data),packed_sha256=hashlib.sha256(data).hexdigest(),parts=parts)));return m,data
class T(unittest.TestCase):
 def test_zip_and_seek(self):
  with tempfile.TemporaryDirectory()as d:
   m,b=fixture(Path(d))
   with VerifiedParts(m)as f:
    self.assertEqual(f.read(40),b[:40]);self.assertEqual(f.seek(-20,2),len(b)-20);self.assertEqual(f.read(),b[-20:]);f.seek(5);self.assertEqual(f.read(80),b[5:85])
    with zipfile.ZipFile(f)as z:self.assertEqual(z.read("a"),b"abcdef"*1000);self.assertEqual(z.read("b"),b"1234"*320)
 def test_corruption(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);m,_=fixture(p);q=p/"p0";a=bytearray(q.read_bytes());a[0]^=1;q.write_bytes(a)
   with self.assertRaises(ValueError):VerifiedParts(m)
if __name__=="__main__":unittest.main()
