import json,tempfile,unittest,base64
from pathlib import Path
from .archive import pack,restore
class TestArchive(unittest.TestCase):
    def test_roundtrip_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';raw=b'{"base64":"'+base64.b64encode(bytes(range(256)))+b'"}\n';p.write_bytes(raw)
            m,v=pack(p);out=Path(d)/'restored.json';restore(m,out);self.assertEqual(out.read_bytes(),raw)
            first=m.parent/v['parts'][0]['name'];b=first.read_bytes();first.write_bytes(b[:-1]+bytes([b[-1]^1]))
            with self.assertRaises(ValueError):restore(m,out)
            first.write_bytes(b);v['parts'][0]['name']='../escape';m.write_text(json.dumps(v))
            with self.assertRaises(ValueError):restore(m,out)
if __name__=='__main__':unittest.main()
