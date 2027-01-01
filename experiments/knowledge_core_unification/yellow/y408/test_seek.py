import tempfile,unittest,numpy as np
from pathlib import Path
from ..y406.archive import encode,rawjson,sha
from ..y381.receipt import pack
from .seek import reblock,Reader
class Test(unittest.TestCase):
 def test_partial_exact_and_external(self):
    a=rawjson({'source':'a','rows':[pack(np.arange(128,dtype=np.float32))]});b=rawjson({'source':'b','rows':[pack(np.arange(128,dtype=np.float32)),pack(np.ones(128,dtype=np.float32))]});old,_=encode([('a',a),('b',b)])
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'archive';p.write_bytes(reblock(old,65536));r=Reader(p)
        self.assertEqual(r.read('a',{'size':len(a),'sha256':sha(a)})[0],a)
        self.assertEqual(r.read('b',{'size':len(b),'sha256':sha(b)})[0],b)
        with self.assertRaises(ValueError):r.read('a',{'size':len(b),'sha256':sha(b)})
        p.write_bytes(p.read_bytes()[:-1]);self.assertRaises(ValueError,Reader,p)
if __name__=='__main__':unittest.main()
