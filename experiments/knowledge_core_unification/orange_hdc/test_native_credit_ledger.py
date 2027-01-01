import unittest,torch,tempfile
from dataclasses import replace
from pathlib import Path
from native_credit_ledger import Ledger,Lesson,Record,encode,decode,digest,write_new,recover
from native_flat_scope import t_sha
class CreditLedger(unittest.TestCase):
 def test_canonical_receiver_and_tamper(self):
    W=torch.zeros(516,50257);f=torch.zeros(516);f[0]=1.;s=t_sha(f@W);p=t_sha(W);r=Record(1,0.,0.,1.,False,0,t_sha(f),s,s,f.numpy().tobytes())
    led=Ledger('a'*64,'b'*64,p,p,p,p,(Lesson(0,0,'c'*64,None,(r,)),Lesson(1,1,'d'*64,p,(r,)),Lesson(2,2,'e'*64,p,(r,))))
    raw=encode(led);self.assertEqual(decode(raw,digest(raw)),led)
    self.assertEqual(recover(W,led)[3],dict(scored=3,lessons=3))
    for bad in (raw[:-1],raw+b'X',b'X'+raw[1:]):
      with self.assertRaises((ValueError,RuntimeError)):decode(bad,digest(bad))
    with self.assertRaises((ValueError,RuntimeError)):decode(raw,'0'*64)
    with tempfile.TemporaryDirectory()as d:
      path=Path(d)/'archive';write_new(path,raw);self.assertEqual(path.read_bytes(),raw)
      with self.assertRaises(FileExistsError):write_new(path,raw)
    bad=replace(led,lessons=(replace(led.lessons[0],rows=(replace(r,budget=1.,dose=1.),)),*led.lessons[1:]));badraw=encode(bad);loaded=decode(badraw,digest(badraw))
    with self.assertRaises((ValueError,RuntimeError)):recover(W,loaded)
    self.assertEqual(t_sha(W),p)
    W[0,0]=1
    with self.assertRaises((ValueError,RuntimeError)):recover(W,led)
