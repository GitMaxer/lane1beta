import unittest
from . import test_active_cue_microzone as fixtures
from .active_cue_revision import revise
from .active_demonstration_authority import retire,DemonstrationAuthority
from .demonstration_transcript import admit

class RevisionTests(unittest.TestCase):
    def test_explicit_correction_and_atomic_failure(self):
        t=fixtures.ActiveCueTests();t.setUp();m=t.m;p=m.acquire(t.r,t.q,t.cg,t.tg,expected=m.pin(),min_participants=2)
        f=retire(t.frames,'b1',expected=t.kw['expected_frames']);nk=dict(t.kw,expected_frames=f.digest());z=t.x.z
        a=DemonstrationAuthority(z.o,z.r,z.rows,f,**nk)
        r=admit(a,t.q,t.cg,('c1','c2'),min_participants=2,**nk)
        self.assertIsNotNone(r)
        with self.assertRaises(ValueError):revise(m,a,t.r,t.q,t.cg,t.tg,expected=p,min_participants=2)
        self.assertEqual(m.pin(),p)
        old=m.query(t.q,t.held,expected=p,expected_encoder='c'*64)
        receipt=revise(m,a,r,t.q,t.cg,('c1','c2'),expected=p,min_participants=2)
        new=m.query(t.q,t.held,expected=receipt.new_pin,expected_encoder='c'*64)
        self.assertIsNotNone(new);self.assertNotEqual(new.field,old.field);self.assertEqual(new.field,r.field)
        self.assertIsNone(m.resolve(old,t.q,t.held,expected=receipt.new_pin,expected_encoder='c'*64,expected_receipt=old.digest()))
        with self.assertRaises(ValueError):revise(m,a,r,t.q,t.cg,('c1','c2'),expected=p,min_participants=2)
