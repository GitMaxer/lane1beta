import torch,unittest
from native_flat_scope import t_sha
from sparse_credit_ledger import full_digest,initial_columns,fetch,recover
from native_credit_ledger import Ledger,Lesson,Record
class SparseLedger(unittest.TestCase):
 def test_streaming_and_receiver(self):
    base=torch.zeros(256,50257);base[0,0]=-0.;W=torch.zeros(516,50257);W[128:384]=base
    c=torch.tensor([0,5,50256]);v=torch.randn(516,3);v[0,-1]=-0.;X=W.clone();X[:,c]=v
    for slab in (7,32,64):self.assertEqual(full_digest(base,c,v,slab),t_sha(X))
    self.assertTrue(torch.equal(fetch(base,c,v,torch.tensor([5,12])).view(torch.int32),X[:,[5,12]].view(torch.int32)))
    f=torch.zeros(516);f[0]=1.;s=t_sha(f@W);p=t_sha(W);r=Record(1,0.,0.,1.,False,0,t_sha(f),s,s,f.numpy().tobytes())
    led=Ledger('a'*64,'b'*64,p,p,p,p,(Lesson(0,0,'c'*64,None,(r,)),Lesson(1,1,'d'*64,p,(r,)),Lesson(2,2,'e'*64,p,(r,))))
    snapshots,z=recover(base,led);self.assertEqual(z['scored'],3);self.assertEqual(z['peak_columns'],0)
