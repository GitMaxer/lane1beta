from dataclasses import replace
import unittest
import numpy as np
from .bank import Bank,VOCAB,digest
class TestBank(unittest.TestCase):
    def setUp(self):
        self.b=Bank(digest("owner"));self.base=self.b.snapshot()
    def issue(self,**kw):
        d=dict(owner=self.b.owner,expected=self.b.snapshot().sha,source=digest("s"),phase=0,target=50256,rival=5,feature=[.5]*4+[0]*4,score_margin=-1.,native_gain=.1);d.update(kw);return self.b.issue(**d)
    def test_prepare_invisible(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);self.assertEqual(self.b.snapshot(),self.base)
        s=self.b.commit(p,expected=self.base.sha);self.assertEqual(s.generation,1);self.assertEqual(tuple(i for i,_ in s.cols),(5,50256))
    def test_abort(self):
        c=self.issue();self.b.prepare(c,expected=self.base.sha);self.b.abort(c);self.assertEqual(self.b.snapshot(),self.base)
    def test_duplicate_issue(self):
        self.issue()
        with self.assertRaises(ValueError):self.issue()
    def test_fake_receipt(self):
        c=self.issue()
        with self.assertRaises(ValueError):self.b.prepare(replace(c),expected=self.base.sha)
    def test_fake_proposal(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha)
        with self.assertRaises(ValueError):self.b.commit(replace(p),expected=self.base.sha)
    def test_double_commit(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);self.b.commit(p,expected=self.base.sha)
        with self.assertRaises(ValueError):self.b.commit(p,expected=self.base.sha)
    def test_wrong_owner(self):
        with self.assertRaises(ValueError):self.issue(owner=digest("foreign"))
    def test_bad_target(self):
        with self.assertRaises(ValueError):self.issue(target=5)
    def test_bad_phase(self):
        with self.assertRaises(ValueError):self.issue(phase=2)
    def test_nan(self):
        with self.assertRaises(ValueError):self.issue(score_margin=float("nan"))
    def test_nonfinite_phi(self):
        with self.assertRaises(ValueError):self.issue(feature=[float("inf")]*8)
    def test_stale(self):
        with self.assertRaises(ValueError):self.issue(expected=digest("stale"))
    def test_score_unchanged_columns_and_eos(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);s=self.b.commit(p,expected=self.base.sha)
        base=np.arange(VOCAB,dtype=np.float32)*.001;phi=np.array(c.feature,dtype=np.float32);r=self.b.score(base,phi)
        self.assertTrue(np.array_equal(r,base+phi@s.dense(8)))
        self.assertEqual(r[8],base[8]);self.assertGreater(r[50256],base[50256])
    def test_norm_clip(self):
        self.b=Bank(digest("owner"),cap=.05);s=self.b.snapshot();c=self.issue();p=self.b.prepare(c,expected=s.sha);self.assertTrue(p.clipped);n=self.b.commit(p,expected=s.sha);self.assertAlmostEqual(n.norm2**.5,.05,places=7)
    def test_zero_margin_deficit(self):
        c=self.issue(score_margin=5.);p=self.b.prepare(c,expected=self.base.sha);self.assertEqual(p.tau,0.);s=self.b.commit(p,expected=self.base.sha);self.assertFalse(s.cols)
    def test_no_alias_to_base(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);self.b.abort(c)
        with self.assertRaises(ValueError):self.b.commit(p,expected=self.base.sha)
        self.assertEqual(self.b.snapshot(),self.base)
    def test_preview_not_visible_and_recovery(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);want=self.b.preview(p)
        self.assertEqual(self.b.snapshot(),self.base)
        old=self.b.commit(p,expected=self.base.sha);self.assertEqual(want,old)
        fresh=Bank(self.b.owner);self.assertEqual(fresh.restore(old,expected=fresh.snapshot().sha),old)
    def test_corrupt_recovery_refused(self):
        c=self.issue();p=self.b.prepare(c,expected=self.base.sha);old=self.b.commit(p,expected=self.base.sha)
        fresh=Bank(self.b.owner)
        with self.assertRaises(ValueError):fresh.restore(replace(old,norm2=999.),expected=fresh.snapshot().sha)
        self.assertEqual(fresh.snapshot().generation,0)
    def test_foreign_recovery_refused(self):
        fresh=Bank(digest("other"))
        with self.assertRaises(ValueError):fresh.restore(self.base,expected=fresh.snapshot().sha)
    def test_unrepresentable_step_refuses_without_publication(self):
        self.b=Bank(digest("owner"),cap=1e39)
        start=self.b.snapshot();c=self.issue(feature=[1.]*8,native_gain=1e308,score_margin=-1e308)
        with self.assertRaises(ValueError):self.b.prepare(c,expected=start.sha)
        self.assertEqual(self.b.snapshot(),start);self.b.abort(c)
    def test_nonfinite_score_and_out_of_bound_features(self):
        self.b=Bank(digest("owner"),cap=1e38)
        start=self.b.snapshot();c=self.issue(feature=[1.]*8,native_gain=1e38,score_margin=-1e39)
        p=self.b.prepare(c,expected=start.sha);post=self.b.commit(p,expected=start.sha)
        with self.assertRaises(ValueError):self.b.score(np.full(VOCAB,3e38,dtype=np.float32),[1.]*8)
        with self.assertRaises(ValueError):self.b.score(np.zeros(VOCAB),[2.]*8)
        self.assertEqual(self.b.snapshot(),post)
if __name__=="__main__":unittest.main()
