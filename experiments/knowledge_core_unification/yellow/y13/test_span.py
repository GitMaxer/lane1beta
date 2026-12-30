import unittest
from dataclasses import replace
import relational_fact_proposal as lp
import panel as rp
from test_index import Tests as BaseTests,query
from span_proof import SpanProof,SpanSlotIndex
class SpanTests(unittest.TestCase):
    def test_exact_span_conflict_revocation_and_revision(self):
        reg=lp.Registry();raw=b'Mia | north'
        a=lp.LiteralOccurrence(rp.SCOPE,'source',0,'a',raw,0,3,'giver','person','Mia')
        b=replace(a,occurrence_id='b',role='receiver')
        c=lp.LiteralOccurrence(rp.SCOPE,'source',0,'c',raw,6,11,'context','place','north')
        for r in (a,b,c):reg.add(r)
        p=SpanProof(reg)
        for r in (a,b,c,replace(a)):self.assertEqual(lp.current(reg,r),p.current(r))
        self.assertFalse(p.current(a));self.assertFalse(p.current(b));self.assertTrue(p.current(c));p.check()
        reg.revoke('b')
        with self.assertRaises(ValueError):p.check()
        p=SpanProof(reg);self.assertTrue(p.current(a));self.assertFalse(p.current(b));self.assertFalse(p.current(replace(a)));p.check()
        a2=replace(a,revision=1,occurrence_id='a2');reg.add(a2)
        p=SpanProof(reg);self.assertFalse(p.current(a));self.assertTrue(p.current(a2));self.assertFalse(p.current(c));p.check()
    def test_foreign_equal_copy(self):
        a,b=lp.Registry(),lp.Registry();x=lp.LiteralOccurrence(rp.SCOPE,'s',0,'o',b'X',0,1,'giver','person','X');a.add(x);b.add(replace(x))
        self.assertTrue(SpanProof(a).current(x));self.assertFalse(SpanProof(b).current(x))
class DenseTests(BaseTests):
    def setUp(self):
        super().setUp()
        for i in range(10):self.new_fact(f'dense-{i}',f'g{i+4}','Mia','Ada','north')
        self.idx=SpanSlotIndex(self.f)
    # Override inherited small inventory test where exact number of still valid
    # positive observations differs; fixture contains >8 actual source rows.
    def test_current_permit_revoke(self):
        with self.idx.active()as f:
            status,p=f.qualify(*self.forward);self.assertEqual(status,'QUALIFIED');self.assertTrue(f.current(p,*self.forward))
            f.sources.revoke(self.b.context.occurrence_id);self.assertFalse(f.current(p,*self.forward));self.assertEqual(f.qualify(*self.forward)[0],'QUALIFIED')
        self.assertNotIn('_qualify',vars(self.f))
    def test_same_span_conflict_and_revoke(self):
        q=self.forward
        self.assertEqual(self.pair(q)[0],'QUALIFIED')
        b=replace(self.a.giver,occurrence_id='contrary',role='receiver')
        self.f.sources.add(b);self.assertEqual(self.pair(q)[0],'QUALIFIED')
        self.f.sources.revoke('contrary');self.assertEqual(self.pair(q)[0],'QUALIFIED')
if __name__=='__main__':unittest.main()
