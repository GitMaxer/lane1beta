import unittest,zlib,numpy as np
from .archive import encode,decode,rawjson,REF,sha
from ..y381.receipt import pack
class Test(unittest.TestCase):
 def test_exact_cross_owner_and_mutation(self):
    p=pack(np.arange(128,dtype=np.float32));r=pack(np.arange(128,dtype=np.int32),'<i4')
    files=[('a',rawjson({'source':'a','rows':[p,p,r]})),('b',rawjson({'source':'b','rows':[p,r]}))]
    blob,s=encode(files);self.assertEqual(decode(blob),files);self.assertEqual(s['unique_receipts'],2);self.assertEqual(s['occurrences'],5)
    flip=bytearray(blob);flip[-1]^=1
    with self.assertRaises((ValueError,zlib.error)):decode(bytes(flip))
    with self.assertRaises(ValueError):decode(blob[:-1])
 def test_external_pins(self):
    original=rawjson({'source':'a','rows':[pack(np.zeros(4,dtype=np.float32))]});expected={'source-a':{'size':len(original),'sha256':sha(original)}}
    blob,_=encode([('source-a',original)]);self.assertEqual(decode(blob,expected=expected),[('source-a',original)])
    changed=rawjson({'source':'b','rows':[pack(np.zeros(4,dtype=np.float32))]});forged,_=encode([('source-a',changed)])
    with self.assertRaises(ValueError):decode(forged,expected=expected)
    with self.assertRaises(ValueError):decode(blob,expected={})
 def test_refusal(self):
    with self.assertRaises(ValueError):encode([('a',rawjson({REF:0}))])
    with self.assertRaises(ValueError):encode([('a',rawjson({})),('a',rawjson({}))])
    p=pack(np.arange(8,dtype=np.float32));p['sha256']='0'*64
    with self.assertRaises(ValueError):encode([('a',rawjson(p))])
if __name__=='__main__':unittest.main()
