import unittest
from dataclasses import replace
import numpy as np
from .learner import Source,Example,fit,route,ContextReceipt,digest
from .qualification import Ledger,Witness,FrameQualification,guard

def sample(j,label=0,pred=30):
    # Structural context token differs by label; names/predicate are masked.
    ids=(100+j,11+label,pred,12,200+j)
    rng=np.random.default_rng(j)
    return Source(f'observed-{j}',ids,((0,1),(4,5)),(2,3),rng.normal(size=(5,64)),rng.normal(size=64))
def data():
    return [Example('g'+str(j),sample(j,j%3),j%3) for j in range(90)]
class Tests(unittest.TestCase):
    def test_group_disjoint_and_content_repeat(self):
        rows=data()
        with self.assertRaises(ValueError):fit(rows[:60],rows[59:],'masked_lexical')
        altered=replace(rows[0].source,views=rows[0].source.views*2)
        with self.assertRaises(ValueError):fit(rows[:60],rows[60:]+[Example('fresh',altered,0)],'masked_lexical')
    def test_source_ledger_conflict_and_revoke(self):
        a,b=Witness('a',sample(101),'directional'),Witness('b',sample(102),'directional')
        z=Ledger()
        l=z.update((a,),expected_pin=z.pin);self.assertEqual(l.read(a.source),'unknown')
        r=l.update((b,),expected_pin=l.pin);self.assertEqual(r.read(a.source),'directional')
        self.assertEqual(r.read(sample(103,pred=31)),'unknown')
        bad=Witness('bad',sample(104),'unqualified')
        w=r.update((bad,),expected_pin=r.pin);self.assertEqual(w.read(a.source),'unknown')
        self.assertEqual(w.update(revoke=(bad.pin,),expected_pin=w.pin).read(a.source),'directional')
        with self.assertRaises(ValueError):r.update((bad,),expected_pin=z.pin)
        with self.assertRaises(ValueError):Witness('fake',sample(105),'directional','prediction')
        with self.assertRaises(ValueError):r.update((Witness('dup',replace(a.source,views=a.source.views*2),'directional'),),expected_pin=r.pin)
    def test_exact_source_and_scope_and_no_execution(self):
        rows=data();m=fit(rows[:60],rows[60:],'masked_lexical');f=FrameQualification.create(rows[:60],rows[60:])
        src=sample(150);r=ContextReceipt.from_observation('dyadic-event',src.pin,src.views,src.spans)
        z=Ledger();l=z.update((Witness('x',sample(151),'directional'),Witness('y',sample(152),'directional')),expected_pin=z.pin)
        def read(memory=l,receipt=r,expected=None,source=src):
            return guard(m,f,memory,source,receipt,expected_pin=expected or digest((m.pin,f.pin,memory.pin)),expected_source_pin=src.pin)
        self.assertEqual(read().status,'candidate')
        self.assertEqual(read().vector.shape,(256,));self.assertFalse(read().execution_permitted);self.assertIsNone(read().witnessed)
        self.assertEqual(read(memory=z).status,'unqualified_predicate')
        self.assertEqual(read(receipt=replace(r,origin='inferred')).status,'independent_context_required')
        self.assertEqual(read(receipt=replace(r,context='elsewhere')).status,'scope_disagreement')
        self.assertEqual(read(expected='a'*64).status,'foreign_generation')
        self.assertEqual(read(source=replace(src,text=src.text+' other')).status,'source_view_mismatch')
    def test_frame_qualification_requires_multiple_groups_and_consensus(self):
        rows=data()
        f=FrameQualification.create(rows[:60],rows[60:]);self.assertEqual(len(f.admitted),2)
        bad=Example('new',sample(155,0),1)
        f2=FrameQualification.create(rows[:60],rows[60:]+[bad]);self.assertEqual(len(f2.admitted),1)
if __name__=='__main__':unittest.main()
