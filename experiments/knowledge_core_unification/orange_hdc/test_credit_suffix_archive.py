import torch,unittest
from native_flat_scope import t_sha
from native_credit_ledger import Ledger,Lesson,Record,encode as original,digest
from credit_suffix_archive import encode,decode
from sparse_credit_ledger import full_digest,recover
from compact_phase_archive import empty,encode as phase_encode,decode as phase_decode
class CreditSuffix(unittest.TestCase):
 def test_exact_suffix_checkpoint_and_wrong_parent(self):
    base=torch.zeros(256,50257);c,v=empty();p=full_digest(base,c,v);W=torch.zeros(516,50257);f=torch.zeros(516);f[0]=1;s=t_sha(f@W);r=Record(1,0.,0.,1.,False,0,t_sha(f),s,s,f.numpy().tobytes())
    full=Ledger('a'*64,'b'*64,p,p,p,p,(Lesson(0,0,'c'*64,None,(r,)),Lesson(1,1,'d'*64,p,(r,)),Lesson(2,2,'e'*64,p,(r,))))
    h=digest(original(full));raw=encode(full,h);kw=dict(full_sha=h,source_sha=full.source_sha,initial_sha=p,A_sha=p,B1_sha=p,B3_sha=p);suffix=decode(raw,digest(raw),**kw);self.assertEqual(len(suffix.lessons),2)
    q,_=phase_encode(base,[(c,v)],full.source_sha,h,p,(p,),True);a=phase_decode(base,q,digest(q),full.source_sha,h,p,(p,))[0]
    snaps,z=recover(base,suffix,initial_snapshot=a,start_phase=1);self.assertEqual(z['scored'],2);self.assertEqual(len(snaps),2)
    for bad in(raw[:-1],raw+b'X'):
      with self.assertRaises((ValueError,RuntimeError)):decode(bad,digest(bad),**kw)
    with self.assertRaises((ValueError,RuntimeError)):decode(raw,digest(raw),**{**kw,'A_sha':'0'*64})
