import unittest,base64,zlib,struct
from .codec import encode,decode
class TestCodec(unittest.TestCase):
    def test_exact(self):
        tok=base64.b64encode(bytes(range(256)));raw=b'{\n "base64" : "'+tok+b'", "x": {"base64":"'+tok+b'"}, "bad": {"base64":"bad=="}, "s": "raw"\n}'
        out,info=encode(raw);self.assertEqual(decode(out),raw);self.assertEqual(info['tokens'],2);self.assertEqual(info['unique'],1);self.assertEqual(encode(raw)[0],out)
    def test_corruption(self):
        raw=b'{"base64":"AAAA"}';out,_=encode(raw)
        for bad in (out[:-1],out+b'x',zlib.compress(b'bad')):
            with self.assertRaises((ValueError,zlib.error)):decode(bad)
        b=bytearray(zlib.decompress(out));b[60]^=1
        with self.assertRaises(ValueError):decode(zlib.compress(b))
if __name__=='__main__':unittest.main()
