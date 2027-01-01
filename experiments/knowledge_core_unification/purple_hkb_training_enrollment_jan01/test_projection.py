import unittest,numpy as np
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,tt_shapes,design
from .projection import project,scope_grid
class ProjectionTests(unittest.TestCase):
    def test_exact_rule_and_scope_outside(self):
        support=tuple((1,) if i<2 else tuple(range(n))for i,n in enumerate(SHAPE));x=scope_grid(SHAPE,support);rng=np.random.default_rng(42);n=design(x,SHAPE,2).shape[1]
        spec=Spec('rule',SHAPE,2,(rng.normal(0,.01,n).astype('<f8').tobytes(),));p,m=project(spec,support);self.assertEqual(spec.predict(x).tobytes(),p.predict(x).tobytes());self.assertLess(m['projected_blob_bytes'],m['original_blob_bytes'])
        y=x[:1].copy();y[0,0]=0
        with self.assertRaises(ValueError):p.predict(y)
    def test_exact_tt_and_cp(self):
        r=np.random.default_rng(43);support=tuple((1,) if i<3 else tuple(range(n))for i,n in enumerate(SHAPE));x=scope_grid(SHAPE,support)
        for fam,shapes in [('tt',tt_shapes(SHAPE,2)),('cp',[(n,2)for n in SHAPE])]:
            s=Spec(fam,SHAPE,2,tuple(r.normal(0,.2,z).astype('<f8').tobytes()for z in shapes));p,m=project(s,support);self.assertEqual(s.predict(x).tobytes(),p.predict(x).tobytes());self.assertLess(m['projected_blob_bytes'],m['original_blob_bytes'])
if __name__=='__main__':unittest.main()
