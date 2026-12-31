import unittest,numpy as np
from .test_active_demonstration_authority import ActiveDemonstrationTests
from .active_demonstration_authority import observe,register,retire,DemonstrationAuthority
from .demonstration_transcript import admit,resolve

class TranscriptTests(unittest.TestCase):
    def setUp(self):
        z=ActiveDemonstrationTests();z.setUp();self.z=z
        def f(i):
            x=np.zeros((64,6));x[:,i]=1.;return x
        rows=z.frames.rows+(observe('repeat','held','current',f(0)),observe('wrong_repeat','held','current',f(1)),observe('b1_repeat','demo1','demonstration',f(1)),observe('current_other','separate','current',f(0)),observe('unknown_demo','demo4','demonstration',f(4)))
        self.frames=register('b'*64,rows)
        self.kw=dict(z.kw,expected_frames=self.frames.digest())
        self.a=DemonstrationAuthority(z.o,z.r,z.rows,self.frames,**self.kw)
    def test_strict_consensus(self):
        a=self.a;kw=dict(self.kw,min_participants=2);cur=('current','repeat');groups=('b1','b1_repeat','b2','unknown_demo')
        r=admit(a,(1,2),cur,groups,**kw);self.assertIsNotNone(r);self.assertEqual(r.qualified_participants,2)
        d=resolve(a,r,(1,2),cur,groups,expected_receipt=r.digest(),**kw);self.assertEqual(d.vector,r.field);self.assertFalse(d.execution_permitted)
        unknown=next(z for z in self.frames.rows if z.group=='unknown_demo');self.assertIn(unknown.digest(),r.proof)
        for g in [('b1','b1_repeat'),('b1','b2','c1'),('b1','c1'),('b1','b2','b1'),('a1','b2')]:
            self.assertIsNone(admit(a,(1,2),cur,g,**kw))
        for c in [('current','wrong_repeat'),('current','current_other'),('current','current')]:
            self.assertIsNone(admit(a,(1,2),c,groups,**kw))
        self.assertIsNone(resolve(a,r,(1,2),cur,groups[:-1],expected_receipt=r.digest(),**kw))
        # Even rejected measurement belongs to the source transcript.
        f=retire(self.frames,'unknown_demo',expected=self.kw['expected_frames']);nk=dict(self.kw,expected_frames=f.digest())
        b=DemonstrationAuthority(self.z.o,self.z.r,self.z.rows,f,**nk)
        self.assertIsNone(resolve(b,r,(1,2),cur,groups,expected_receipt=r.digest(),min_participants=2,**nk))
        x=admit(b,(1,2),cur,groups[:-1],min_participants=2,**nk);self.assertEqual(x.field,r.field);self.assertNotEqual(x.proof,r.proof)
