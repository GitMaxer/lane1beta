import unittest,threading
from dataclasses import replace
from . import test_demonstration_transcript as fixtures
from .transcript_generation_authority import TranscriptGenerationAuthority

class TranscriptGenerationTests(unittest.TestCase):
    def setUp(self):
        x=fixtures.TranscriptTests();x.setUp();self.x=x
        z=x.z;self.a=TranscriptGenerationAuthority(z.o,z.r,z.rows,x.frames,**x.kw)
        self.q=(1,2);self.cg=('current','repeat');self.tg=('b1','b2','unknown_demo');self.p=self.a.pin()
        self.r=self.a.issue(self.q,self.cg,self.tg,min_participants=2,expected=self.p);self.assertIsNotNone(self.r)
        self.kw=dict(min_participants=2,expected=self.p,expected_receipt=self.r.digest())
    def test_exact_generation(self):
        a=self.a;r=self.r;k=self.kw
        self.assertTrue(a.check(r,self.q,self.cg,self.tg,**k))
        self.assertFalse(a.check(replace(r,field=r.field[::-1]),self.q,self.cg,self.tg,**k))
        self.assertFalse(a.check(r,(1,3),self.cg,self.tg,**k));self.assertFalse(a.check(r,self.q,self.cg,self.tg[:-1],**k))
        self.assertFalse(a.check(r,self.q,self.cg,self.tg,**dict(k,min_participants=True)))
        p2=a.retire_frame('unknown_demo',expected=self.p);self.assertFalse(a.check(r,self.q,self.cg,self.tg,**k))
        self.assertIsNone(a.issue(self.q,self.cg,self.tg,min_participants=2,expected=p2))
        r2=a.issue(self.q,self.cg,self.tg[:-1],min_participants=2,expected=p2);self.assertEqual(r2.field,r.field);self.assertNotEqual(r2.proof,r.proof)
        with self.assertRaises(ValueError):a.retire_chart('transition_fit010',expected=self.p)
        p3=a.retire_chart('transition_fit010',expected=p2)
        self.assertIsNone(a.issue(self.q,self.cg,self.tg[:-1],min_participants=2,expected=p3))
    def test_atomic_tick_guard(self):
        a=self.a;r=self.r;k=self.kw;attempt=threading.Event();done=threading.Event();out=[]
        def update():
            attempt.set();out.append(a.retire_frame('unknown_demo',expected=self.p));done.set()
        with a.tick_guard(r,self.q,self.cg,self.tg,**k) as good:
            self.assertTrue(good);th=threading.Thread(target=update);th.start();self.assertTrue(attempt.wait(1));self.assertFalse(done.wait(.02))
        th.join(timeout=2);self.assertTrue(done.is_set());self.assertEqual(out[0].epoch,1)
        with a.tick_guard(r,self.q,self.cg,self.tg,**k) as good:self.assertFalse(good)
