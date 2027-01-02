import unittest
import numpy as np
from .region import Region, QueryRegion, SourcePin


class TestRegion(unittest.TestCase):
    def setUp(self):
        self.pin = SourcePin('A', 'v1')
        self.box = Region('local', np.eye(2), [-1,-1], [1,1], (self.pin,))
        self.cut = Region('local', np.eye(2), [-.2,-.2], [.2,.2], (SourcePin('B','v2'),))
        self.x = np.array([[0,0],[.5,.5],[1,1],[2,2],[.2,0]])
        self.versions = {'A':'v1','B':'v2'}

    def test_explicit_exclusion_preserves_unknown(self):
        np.testing.assert_array_equal(QueryRegion(self.box,(self.cut,)).evaluate(self.x, chart='local', source_versions=self.versions), [-1,1,0,-1,0])

    def test_intersection(self):
        b = self.box.intersect(self.cut)
        np.testing.assert_array_equal(b.membership(self.x), self.cut.membership(self.x))

    def test_rotation_and_translation_invariance(self):
        rng = np.random.default_rng(42)
        for d in (2,8,64):
            r, _ = np.linalg.qr(rng.normal(size=(d,d)))
            shift = rng.normal(size=d)
            box = Region('a', rng.normal(size=(d,d)), np.full(d,-3), np.full(d,3), (self.pin,))
            x = rng.normal(size=(200,d))
            np.testing.assert_array_equal(box.membership(x), box.reorient('b',r,shift).membership(x @ r.T + shift))

    def test_stale_and_conflicting_sources_fail_closed(self):
        with self.assertRaises(ValueError):
            QueryRegion(self.box,(self.cut,)).evaluate(self.x, chart='local', source_versions={'A':'v1','B':'new'})
        with self.assertRaises(ValueError):
            self.box.intersect(Region('local', np.eye(2),[-1,-1],[1,1],(SourcePin('A','v2'),)))
        with self.assertRaises(ValueError):
            QueryRegion(self.box).evaluate(self.x, chart='foreign', source_versions=self.versions)

    def test_copy_and_immutable(self):
        a=np.eye(2)
        box=Region('local',a,[-1,-1],[1,1],(self.pin,))
        a[0,0]=99
        self.assertEqual(box.a[0,0],1)
        with self.assertRaises(ValueError): box.a.setflags(write=True)
        with self.assertRaises(ValueError): box.reorient('x',2*np.eye(2),[0,0])

    def test_progressive_permutation_and_cost(self):
        query=QueryRegion(self.box,(self.cut,))
        rng=np.random.default_rng(42)
        x=np.r_[self.x,rng.uniform(-3,3,size=(200,2))]
        expected=query.evaluate(x,chart='local',source_versions=self.versions)
        for order in [(0,1),(1,0),query.calibrate_order(x[:100],chart='local',source_versions=self.versions)]:
            actual, work=query.evaluate_progressive(x,chart='local',source_versions=self.versions,order=order)
            np.testing.assert_array_equal(actual,expected)
            self.assertLessEqual(work,len(x)*4)
        with self.assertRaises(ValueError):
            query.evaluate_progressive(x,chart='local',source_versions=self.versions,order=(0,0))
        with self.assertRaises(ValueError):
            query.evaluate_progressive(x,chart='local',source_versions={'A':'v1'},order=(0,1))

    def test_overflow_refuses(self):
        region=Region('a',[[1e200]],[-1],[1],(self.pin,))
        np.testing.assert_array_equal(region.membership([[1e200]]), [0])

if __name__ == '__main__': unittest.main()
