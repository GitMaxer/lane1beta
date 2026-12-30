import itertools,unittest
import torch
import trace_bank as tb
from replay_basis import payload_basis,BasisReadScope,MemoBasisReadScope
import test_trace_bank as shared
def native(owner,payloads):
    ref=tb._reference(owner)
    for p in payloads:tb._REGISTER(ref,0,list(p))
    return ref
class AlgebraTests(unittest.TestCase):
    def test_exhaustive_ordered_native_exact(self):
        owner=type('Owner',(),{'max_pos':8})()
        patterns=((),(0,),(1,),(0,1))
        count=0
        for n in range(1,7):
            for p in itertools.product(patterns,repeat=n):
                b=payload_basis(p,8)
                self.assertLessEqual(len(b),2)
                self.assertTrue(tb.trace_equal(native(owner,p),native(owner,b)),p)
                count+=1
        self.assertEqual(count,5460)
    def test_revocation_subsequence_exact(self):
        owner=type('Owner',(),{'max_pos':8})()
        p=((),(1,),(1,),(),(2,),(1,),(2,),())
        count=0
        for mask in itertools.product((False,True),repeat=len(p)):
            q=tuple(x for x,k in zip(p,mask)if k)
            if not q:continue
            self.assertTrue(tb.trace_equal(native(owner,q),native(owner,payload_basis(q,8))))
            count+=1
        self.assertEqual(count,255)
    def test_adversarial_invalid_after_conflict(self):
        for bad in ((-1,),(True,),(2**31,),[1],tuple(range(9))):
            with self.assertRaises(ValueError):payload_basis(((1,),(2,),bad),8)
    def test_conflict_after_empty_asymmetry(self):
        self.assertEqual(payload_basis(((),(1,),(),(1,)),8),((1,),()))
        self.assertEqual(payload_basis(((),(),(1,),(1,)),8),((1,),))
        self.assertEqual(payload_basis(((),(),()),8),((),))
class ScopedTests(shared.Tests):
    candidate=BasisReadScope
    def setUp(self):
        super().setUp()
        self._stock_read=self.bank.read_scope
        self.bank.read_scope=lambda owner,lease:self.candidate(self.bank,owner,lease)
    def read(self,k,prefix=(),pos=0,syntax=None):
        l,d=self.lease(k)
        with l,self._stock_read(self.ro,l)as stock,self.bank.read_scope(self.ro,l)as fast:
            args=(self.c[k],d,d.vector if syntax is None else syntax);kw=dict(prefix=prefix,pos=pos)
            a=stock.apical_context(*args,**kw);b=fast.apical_context(*args,**kw)
            self.assertEqual(a,b);return b
    def test_empty_after_nonempty_revoke(self):
        self.write('a','leading',[]);self.write('para','first',[1,7]);self.write('conflicting','empty-conflict',[])
        self.assertEqual(self.read('query')['trace_status'],'ambiguous')
        self.r.revoke(self.src['conflicting'][1].occurrence_id)
        self.assertEqual(self.read('query')['trace'],[1,7])
        self.r.revoke(self.src['para'][1].occurrence_id)
        self.assertEqual(self.read('query')['trace_status'],'missing')
class MemoScopedTests(ScopedTests):
    candidate=MemoBasisReadScope
    def test_exact_annotation_source_revoke_between_reads(self):
        for i in range(8):self.write('a' if i%2==0 else 'para',str(i),[1,7])
        self.assertEqual(self.read('query')['trace'],[1,7])
        self.r.revoke(self.src['a'][1].occurrence_id)
        self.assertEqual(self.read('query')['trace'],[1,7])
        self.r.revoke(self.src['para'][1].occurrence_id)
        self.assertEqual(self.read('query')['trace_status'],'missing')
        self.r.revoke(self.src['conflicting'][1].occurrence_id)
        self.assertEqual(self.read('query')['trace_status'],'no_authority')
if __name__=='__main__':unittest.main()
