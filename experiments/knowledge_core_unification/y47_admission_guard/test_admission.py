import asyncio,threading,dataclasses,unittest,copy
import torch
from admission import Lease,Witness
class Obj:pass
def fixture():
    owner,query=Obj(),Obj();token=object()
    state=[Witness('literal',1,'a'*64,'b'*64,2,7,3,'c'*64,token,True,True,True,True,True)]
    lease=Lease(owner,query,token,lambda:state[0]);return owner,query,state,lease
class Tests(unittest.TestCase):
    def test_exact_valid_and_one_use(self):
        o,q,s,l=fixture();x=torch.arange(516,dtype=torch.float32)
        with l:
            f=l.issue(o,q,0,'forward');y=l.transform(o,q,f,0,'forward',x,.25)
            self.assertTrue(torch.equal(y[:384],x[:384]));self.assertTrue(torch.equal(y[512:],x[512:]));self.assertTrue(torch.equal(y[384:512],x[384:512]*.25))
            with self.assertRaises(RuntimeError):l.consume(o,q,f,0,'forward')
            with self.assertRaises(RuntimeError):l.issue(o,q,0,'forward')
            t=l.issue(o,q,0,'transpose');z=l.transform(o,q,t,0,'transpose',x,.25);self.assertTrue(torch.equal(y,z))
            f2=l.issue(o,q,1,'forward');self.assertIs(l.transform(o,q,f2,1,'forward',x,1),x)
        with self.assertRaises(RuntimeError):l.issue(o,q,2,'forward')
    def test_revoked_fact_row_source_query(self):
        for attr in ('current_fact','current_row','current_source','current_query_lease','onset'):
            o,q,s,l=fixture();x=torch.ones(516);f=l.issue(o,q,0,'forward');s[0]=dataclasses.replace(s[0],**{attr:False})
            with self.assertRaises(RuntimeError):l.transform(o,q,f,0,'forward',x,0)
            self.assertTrue(torch.equal(x,torch.ones_like(x)))
            s[0]=dataclasses.replace(s[0],**{attr:True})
            with self.assertRaises(RuntimeError):l.consume(o,q,f,0,'forward')
            with self.assertRaises(RuntimeError):l.issue(o,q,0,'transpose')
    def test_changed_revision_or_token(self):
        for attr,value in (('source_revision',5),('fact_revision',9),('row_revision',8),('row_id',9),('query_lease',object()),('source_digest','d'*64),('fact_digest','d'*64),('row_digest','d'*64)):
            o,q,s,l=fixture();f=l.issue(o,q,0,'forward');s[0]=dataclasses.replace(s[0],**{attr:value})
            with self.assertRaises(RuntimeError):l.consume(o,q,f,0,'forward')
    def test_foreign_copied_and_wrong_hop(self):
        o,q,s,l=fixture();f=l.issue(o,q,0,'forward')
        for a,b,c in ((Obj(),q,f),(o,Obj(),f),(o,q,copy.copy(f))):
            with self.assertRaises(RuntimeError):l.consume(a,b,c,0,'forward')
        with self.assertRaises(RuntimeError):l.consume(o,q,f,1,'forward')
        with self.assertRaises(RuntimeError):l.consume(o,q,f,0,'forward')
    def test_missing_current_and_skip_forward(self):
        o,q,s,l=fixture();s[0]=None
        with self.assertRaises(RuntimeError):l.issue(o,q,0,'forward')
        with self.assertRaises(RuntimeError):l.issue(o,q,0,'transpose')
        with self.assertRaises(RuntimeError):l.issue(o,q,1,'transpose')
    def test_foreign_thread_and_task(self):
        o,q,s,l=fixture();f=l.issue(o,q,0,'forward');blocked=[]
        def attempt():
            try:l.consume(o,q,f,0,'forward')
            except RuntimeError:blocked.append(True)
        t=threading.Thread(target=attempt);t.start();t.join();self.assertEqual(blocked,[True])
        async def misuse():attempt()
        asyncio.run(misuse());self.assertEqual(blocked,[True,True]);l.consume(o,q,f,0,'forward')
    def test_valid_forward_then_revoked_transpose(self):
        o,q,s,l=fixture();f=l.issue(o,q,0,'forward');l.consume(o,q,f,0,'forward')
        t=l.issue(o,q,0,'transpose');s[0]=dataclasses.replace(s[0],current_fact=False)
        with self.assertRaises(RuntimeError):l.consume(o,q,t,0,'transpose')
    def test_owner_lifetime_and_context_exception(self):
        o,q,s,l=fixture()
        with self.assertRaises(ValueError):
            with l:raise ValueError('fixture')
        with self.assertRaises(RuntimeError):l.issue(o,q,0,'forward')

    def test_same_hop_witness_change_between_forward_and_transpose_mint(self):
        o,q,s,l=fixture();f=l.issue(o,q,0,'forward');l.consume(o,q,f,0,'forward')
        s[0]=dataclasses.replace(s[0],source_revision=2)
        with self.assertRaises(RuntimeError):l.issue(o,q,0,'transpose')
        s[0]=dataclasses.replace(s[0],source_revision=1)
        with self.assertRaises(RuntimeError):l.issue(o,q,0,'transpose')
    def test_new_query_lease_requires_new_transaction(self):
        o,q,s,l=fixture();f=l.issue(o,q,0,'forward');l.consume(o,q,f,0,'forward')
        s[0]=dataclasses.replace(s[0],query_lease=object())
        with self.assertRaises(RuntimeError):l.issue(o,q,1,'forward')
    def test_nested_scope_and_foreign_close(self):
        o,q,s,l=fixture()
        with l:
            with self.assertRaises(RuntimeError):l.__enter__()
            with self.assertRaises(RuntimeError):l.close(Obj(),q)
            f=l.issue(o,q,0,'forward');l.consume(o,q,f,0,'forward')
    def test_reentrant_supplier_and_rowless_input(self):
        o,q=Obj(),Obj();token=object();holder=[]
        def supplier():
            with self.assertRaises(RuntimeError):holder[0].issue(o,q,0,'forward')
            return Witness('s',1,'a'*64,'b'*64,2,None,3,'c'*64,token,True,True,False,True,True)
        holder.append(Lease(o,q,token,supplier))
        with self.assertRaises(RuntimeError):holder[0].issue(o,q,0,'forward')

    def test_symmetric_gain_required_and_wrong_gain_burned(self):
        o,q,s,l=fixture();x=torch.ones(516);f=l.issue(o,q,0,'forward')
        l.transform(o,q,f,0,'forward',x,.25)
        t=l.issue(o,q,0,'transpose')
        with self.assertRaises(RuntimeError):l.transform(o,q,t,0,'transpose',x,0.)
        with self.assertRaises(RuntimeError):l.transform(o,q,t,0,'transpose',x,.25)
        self.assertTrue(torch.equal(x,torch.ones_like(x)))
