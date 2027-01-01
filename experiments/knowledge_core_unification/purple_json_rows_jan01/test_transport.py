import tempfile,unittest
from pathlib import Path
from .transport import raw,split,verify,LIMIT
class Tests(unittest.TestCase):
 def test_exact_and_tamper(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'data.json';p.write_bytes(raw({'v':list(range(100000)),'nested':{'rows':[{'text':'x'*13000,'n':i}for i in range(90)]},'unicode':'тест'}));m=split(p);q=p.with_suffix('.parts')/'manifest.json';self.assertEqual(verify(q),p.read_bytes());self.assertLessEqual(max(x['bytes']for x in m['parts']),LIMIT);z=q.parent/m['parts'][0]['file'];z.write_bytes(z.read_bytes()+b' ')
   with self.assertRaises(ValueError):verify(q)
 def test_uncanonical_refuses(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'data.json';p.write_text('{"a":1}')
   with self.assertRaises(ValueError):split(p)
if __name__=='__main__':unittest.main()
