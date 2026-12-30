import base64,json,tempfile,unittest,zipfile
from pathlib import Path
import receipt_archive as a
class Tests(unittest.TestCase):
    def test_lossless_duplicate_binary(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d);b=base64.b64encode(bytes(range(256))).decode()
            raw=a.canon(dict(stage='a',score_f32_b64=b,tensor=dict(b64=b)))+a.canon(dict(stage='b',score_f32_b64=b,other=[None,{}]))
            (p/'in').write_bytes(raw)
            m=a.pack(p/'in',p/'z');self.assertEqual(m['unique_blobs'],1);self.assertEqual(m['refs'],3)
            self.assertEqual(a.unpack(p/'z',p/'out'),m);self.assertEqual((p/'out').read_bytes(),raw)
    def test_reject_noncanonical_source(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d);(p/'in').write_text('{"b": 1}\n')
            with self.assertRaises(ValueError):a.pack(p/'in',p/'z')
    def test_tamper_blob_refuses_publish(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d);(p/'in').write_bytes(a.canon({'b64':'AQID'}));a.pack(p/'in',p/'z')
            with zipfile.ZipFile(p/'z')as src,zipfile.ZipFile(p/'bad','x')as dst:
                for n in src.namelist():dst.writestr(n,b'\x00\x00\x00'if n.startswith('blobs/')else src.read(n))
            with self.assertRaises(ValueError):a.unpack(p/'bad',p/'out')
            self.assertFalse((p/'out').exists())
    def test_reserved_marker_refuses_input(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d);(p/'in').write_bytes(a.canon({a.MARK:'hello'}))
            with self.assertRaises(ValueError):a.pack(p/'in',p/'z')
if __name__=='__main__':unittest.main()
