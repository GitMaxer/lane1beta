import unittest,numpy as np
from . import test_demonstration_transcript as fixtures
from .active_demonstration_authority import observe,register,retire,DemonstrationAuthority
from .demonstration_transcript import admit
from .active_cue_microzone import ActiveCueMemory

class ActiveCueTests(unittest.TestCase):
    def setUp(self):
        x=fixtures.TranscriptTests();x.setUp();self.x=x
        def f(i):
            z=np.zeros((64,6));z[:,i]=1.;return z
        def encode(q):
            a=np.zeros(64);a[q[0]%64]=1.;return a
        rows=x.frames.rows+(observe('c2','demo2','demonstration',f(2)),observe('hold1','independent','current',f(0)),observe('hold2','independent','current',f(0)))
        self.frames=register('b'*64,rows);self.kw=dict(x.kw,expected_frames=self.frames.digest())
        z=x.z;self.a=DemonstrationAuthority(z.o,z.r,z.rows,self.frames,**self.kw)
        self.m=ActiveCueMemory(self.a,encode,'c'*64);self.q=(1,2);self.cg=('current','repeat');self.tg=('b1','b2');self.held=('hold1','hold2')
        self.r=admit(self.a,self.q,self.cg,self.tg,min_participants=2,**self.kw)
    def test_acquire_and_retire(self):
        m=self.m;p=m.pin();k=dict(expected_encoder='c'*64)
        self.assertIsNone(m.query(self.q,self.held,expected=p,**k))
        p2=m.acquire(self.r,self.q,self.cg,self.tg,expected=p,min_participants=2);self.assertIsNotNone(p2)
        r=m.query(self.q,self.held,expected=p2,**k);self.assertEqual(r.field,self.r.field)
        self.assertIsNone(m.query((2,1),self.held,expected=p2,**k))
        self.assertIsNone(m.query(self.q,self.held,expected=p,**k))
        self.assertFalse(m.resolve(r,self.q,self.held,expected=p2,expected_receipt=r.digest(),**k).execution_permitted)
        f=retire(self.frames,'b1',expected=self.kw['expected_frames']);nk=dict(self.kw,expected_frames=f.digest());z=self.x.z
        a=DemonstrationAuthority(z.o,z.r,z.rows,f,**nk);p3=m.refresh(a,expected=p2)
        self.assertIsNone(m.resolve(r,self.q,self.held,expected=p3,expected_receipt=r.digest(),**k));self.assertIsNone(m.query(self.q,self.held,expected=p3,**k))
        with self.assertRaises(ValueError):m.refresh(self.a,expected=p3)
    def test_conflicting_physical_goals(self):
        m=self.m;p=m.acquire(self.r,self.q,self.cg,self.tg,expected=m.pin(),min_participants=2)
        r=admit(self.a,self.q,self.cg,('c1','c2'),min_participants=2,**self.kw);self.assertIsNotNone(r)
        p=m.acquire(r,self.q,self.cg,('c1','c2'),expected=p,min_participants=2);self.assertIsNotNone(p)
        self.assertIsNone(m.query(self.q,self.held,expected=p,expected_encoder='c'*64))
