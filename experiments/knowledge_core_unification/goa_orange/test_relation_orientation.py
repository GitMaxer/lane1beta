import unittest
import numpy as np
from .relation_orientation import Endpoint,DirectedRelation,fit_relation,direction_cosine,qualify,fit_budget_pair

class RelationOrientationTests(unittest.TestCase):
    def test_explicit_endpoint_scope(self):
        a=Endpoint(1,'A','phone','0'*64,(0.,1.));b=Endpoint(1,'B','phone','1'*64,(1.,0.));r=DirectedRelation(a,b);self.assertEqual(r.reversed().second,a)
        with self.assertRaises(ValueError):DirectedRelation(a,Endpoint(2,'B','phone','1'*64,(1.,0.)))
        with self.assertRaises(ValueError):DirectedRelation(a,Endpoint(1,'B','watch','1'*64,(1.,0.)))
    def test_all_maps_antisymmetric_and_budget(self):
        rng=np.random.default_rng(42);n=100;d=12;x1=rng.normal(size=(n,d));x2=rng.normal(size=(n,d));W=rng.normal(size=(d,d));y1=x1@W;y2=x2@W;g=np.repeat(np.arange(10),10);ctx=[('A','B')if i%2 else('A','C')for i in range(n)]
        models={k:fit_relation(k,x1,x2,y1,y2,g,ctx,.01)for k in ('zero','identity','endpoint','global','gated','random_gate','linear_context','pair_mean','pair_residual')}
        for k,m in models.items():
            a=m.predict(x1,x2,ctx);b=m.predict(x2,x1,[(b,a)for a,b in ctx]);np.testing.assert_allclose(a,-b,rtol=0,atol=2e-14)
            self.assertFalse(m.execution_permitted)
        self.assertLessEqual(abs(models['gated'].model_bytes-models['linear_context'].model_bytes),16)
        np.testing.assert_array_equal(models['gated'].predict(x1,x1,ctx),0.)
    def test_calibration_ties_zero_direction(self):
        a=np.array([[0.,0.],[1.,0.],[0.,1.]]);b=np.array([[0.,0.],[1.,0.],[1.,0.]]);cos,v=direction_cosine(a,b);np.testing.assert_array_equal(v,[False,True,True]);np.testing.assert_array_equal(cos,[-1.,1.,0.])
        self.assertIsNone(qualify([1.,1.],[True,False],[0,1],min_groups=1));self.assertEqual(qualify([2.,1.,0.],[True,True,False],[0,1,2],min_groups=2),1.)
    def test_strong_fallback_and_context_refusal(self):
        from .relation_orientation import qualify_context_pairs
        rng=np.random.default_rng(77);n=24;d=4;x1=rng.normal(size=(n,d));x2=rng.normal(size=(n,d));W=rng.normal(size=(d,d));y1=x1@W;y2=x2@W;g=np.arange(n);ctx=[('A','B')]*12+[('C','D')]*12
        global_model=fit_relation('global',x1,x2,y1,y2,g,ctx,.1);pair=fit_relation('pair_residual',x1,x2,y1,y2,g,ctx,.1)
        unknown=[('A','Z')]*n;np.testing.assert_array_equal(pair.predict(x1,x2,unknown),global_model.predict(x1,x2,unknown))
        q=qualify_context_pairs(ctx,np.asarray([True]*11+[False]+[True]*5+[False]*7),g,accuracy=.8,min_groups=8)
        self.assertIn(('A','B'),q);self.assertNotIn(('C','D'),q);self.assertNotIn(('A','Z'),q)

    def test_budget_pair_no_hidden_origin_or_unknown_fill(self):
        r=np.random.default_rng(42);n=24;d=4;x1=r.normal(size=(n,d));x2=r.normal(size=(n,d));y1=r.normal(size=(n,d));y2=r.normal(size=(n,d));g=np.arange(n);ctx=[('A','B')]*12+[('C','D')]*12
        global_model=fit_relation('global',x1,x2,y1,y2,g,ctx,.1);budget=global_model.model_bytes+d*8+6
        m=fit_budget_pair(x1,x2,y1,y2,g,ctx,global_model,{('A','B'):1.,('C','D'):.5},budget=budget,min_groups=8)
        self.assertEqual(len(m.pair_origins),1);self.assertEqual(m.model_bytes,budget);self.assertEqual(m.pair_origins[0][2].size,0)
        np.testing.assert_array_equal(m.predict(x1[12:],x2[12:],ctx[12:]),global_model.predict(x1[12:],x2[12:],ctx[12:]))
