import tempfile,unittest
from pathlib import Path
import torch
from capture import Recorder,sha,tensor,native_margins,V,EOS
from audit import decode
class Tests(unittest.TestCase):
    def test_exact_f32_roundtrip(self):
        x=torch.tensor([.1,-.2,0.],dtype=torch.float32)
        r=tensor(x);self.assertEqual(r['sha256'],sha(x));self.assertTrue(torch.equal(x,decode(r)))
    def test_corrupt_bytes(self):
        r=tensor(torch.ones(4));r['sha256']='0'*64
        with self.assertRaises(RuntimeError):decode(r)
    def test_full_rivals(self):
        x=torch.zeros(V);x[EOS]=3;x[3]=2;x[4]=1
        r=native_margins(x,4);self.assertEqual(r['global_rival'],EOS);self.assertEqual(r['non_eos_rival'],3);self.assertEqual(r['eos_margin'],-2.);self.assertEqual(r['non_eos_margin'],-1.)
    def test_STOP_excludes_self(self):
        x=torch.zeros(V);x[EOS]=3;x[2]=4
        r=native_margins(x,EOS);self.assertEqual(r['global_rival'],2);self.assertIsNone(r['eos_margin'])
    def test_nonfinite_or_partial_refusal(self):
        for x in (torch.zeros(3),torch.full((V,),torch.nan)):
            with self.assertRaises(RuntimeError):native_margins(x,0)
    def test_unscoped_writer_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r=Recorder(p/'raw.gz',p/'W')
            try:
                calls=[]
                with self.assertRaises(RuntimeError):r.writer(None,None,None,0,{},lambda *a,**k:calls.append(1))
                self.assertEqual(calls,[])
            finally:r.close()
if __name__=='__main__':unittest.main()
