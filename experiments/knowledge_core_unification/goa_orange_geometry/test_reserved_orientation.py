import unittest
import numpy as np
from .geometry import EffectBatch
from .learned_orientation import fit_basis,OrientedMetric
from .reserved_orientation import ReservedOrientation

WIDTH=14;RANK=3;SEED=47291;VERSION='reserved-test'
U=np.linalg.qr(np.random.default_rng(SEED).normal(size=(WIDTH,RANK)),mode='reduced')[0]
Q=np.linalg.qr(U,mode='complete')[0]
EXTRA=Q[:,RANK:RANK+2]
W=np.array([[3.,.5,.9],[.7,2.4,.4],[.4,.8,2.6]])


def batch(seed,prefix,*,anchor=None,new_axis=None,n=480,version=VERSION,mixture_excluding=None):
    rng=np.random.default_rng(seed); x=rng.normal(size=(n,WIDTH))*.25;y=rng.normal(size=(n,WIDTH))*.25
    c=np.eye(3)[rng.integers(0,3,n)] if anchor is None else np.repeat(np.eye(3)[[anchor]],n,axis=0)
    if mixture_excluding is not None:
        c=rng.dirichlet(np.ones(2),size=n);a=np.zeros((n,3));a[:,[i for i in range(3) if i!=mixture_excluding]]=c;c=a
    delta=x-y;pr=delta@U;res=delta-pr@U.T
    target=np.sum(pr*pr*(c@W),axis=-1)+.3*np.sum(res*res,axis=-1)
    if new_axis is not None:target+=18*(delta@EXTRA[:,new_axis])**2
    return EffectBatch(x,y,c,target,tuple(f'{prefix}:e:{i}' for i in range(n)),tuple(f'{prefix}:g:{i//4}' for i in range(n)),version)


def predict(model,b):return model.squared_distance(b.left,b.right,b.context,source_version=b.source_version)


class ReserveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=batch(48101,'fit',n=900);cls.cal=batch(48103,'cal')
        frame=fit_basis(cls.fit,RANK,'random',seed=SEED);cls.base=OrientedMetric.fit(frame,cls.fit,ridge=1e-8)
        cls.reserve=ReservedOrientation.from_metric(cls.base,cls.fit,cls.cal,reserve=1)
        cls.new=batch(48107,'new',anchor=1,new_axis=0,n=900);cls.newcal=batch(48109,'newcal',anchor=1,new_axis=0)
        cls.result=cls.reserve.grow_anchor(1,cls.new,cls.newcal,ridge=1e-8)

    def test_reserved_budget_and_initial_parity(self):
        full=OrientedMetric.fit(fit_basis(self.fit,RANK+1,'random',seed=SEED),self.fit)
        self.assertEqual(full.numeric_nbytes,self.reserve.numeric_nbytes)
        np.testing.assert_array_equal(predict(self.base,self.cal),predict(self.reserve,self.cal))
        self.assertEqual(self.reserve.active,0)

    def test_effect_growth_exact_old_pure_and_mixed_contexts(self):
        r=self.result;self.assertEqual(r.status,'grown');self.assertEqual(r.model.active,1)
        self.assertLess(r.grown_cal_rmse,.5*r.fixed_cal_rmse)
        self.assertGreater(float((r.model.reserve_basis[:,0]@EXTRA[:,0])**2),.9)
        self.assertIs(r.model.frame,self.reserve.frame)
        np.testing.assert_array_equal(r.model.base_weights[[0,2]],self.reserve.base_weights[[0,2]])
        np.testing.assert_array_equal(r.model.corrections[[0,2]],np.zeros((2,1)))
        for b in (batch(48111,'old0',anchor=0),batch(48113,'old2',anchor=2),batch(48117,'mix',mixture_excluding=1)):
            np.testing.assert_array_equal(predict(self.reserve,b),predict(r.model,b))
        self.assertGreater(float(np.max(abs(predict(self.reserve,self.newcal)-predict(r.model,self.newcal)))),.1)

    def test_saturated_refusal_same_geometry_and_receipt(self):
        model=self.result.model
        new=batch(48119,'sat',anchor=0,new_axis=1,n=900);cal=batch(48123,'satcal',anchor=0,new_axis=1)
        r=model.grow_anchor(0,new,cal,min_relative_gain=.99)
        self.assertEqual(r.status,'capacity_saturated');self.assertFalse(r.accepted);self.assertEqual(r.model.active,1)
        np.testing.assert_array_equal(predict(model,cal),predict(r.model,cal))
        self.assertEqual(len(r.model.receipts),len(model.receipts)+1)
        with self.assertRaises(ValueError):r.model.grow_anchor(0,new,cal)

    def test_gate_zero_not_zero_metric_weight(self):
        model=self.result.model;v=model.reserve_basis[:,0];zero=np.zeros(WIDTH)
        # Unrevised anchor has zero correction but nonzero distance along V.
        self.assertGreater(float(model.squared_distance(v,zero,[1,0,0],source_version=VERSION)),0)
        gamma=model.corrections.copy();gamma[1,0]=-model.base_weights[1,-1]+model.floor*2
        positive=ReservedOrientation(model.frame,model.base_weights,model.reserve_basis,gamma,model.active,model.seen_evidence_ids,model.seen_source_groups,model.receipts,model.floor)
        self.assertGreater(float(positive.squared_distance(v,zero,[0,1,0],source_version=VERSION)),0)
        gamma[1,0]=-model.base_weights[1,-1]-.1
        with self.assertRaises(ValueError):ReservedOrientation(model.frame,model.base_weights,model.reserve_basis,gamma,model.active,model.seen_evidence_ids,model.seen_source_groups,model.receipts,model.floor)
        a,b,c=self.cal.left[:60],self.cal.right[:60],self.cal.left[60:120];context=[.3,.5,.2]
        d=lambda x,y:np.sqrt(model.squared_distance(x,y,context,source_version=VERSION))
        np.testing.assert_allclose(d(a,b),d(b,a),atol=2e-14);self.assertTrue(np.all(d(a,c)<=d(a,b)+d(b,c)+1e-12))

    def test_source_and_context_guard(self):
        with self.assertRaises(ValueError):self.result.model.grow_anchor(1,self.new,self.newcal)
        with self.assertRaises(ValueError):self.reserve.grow_anchor(0,self.new,self.newcal)
        stale=batch(48129,'stale',anchor=1,version='stale')
        with self.assertRaises(ValueError):self.reserve.grow_anchor(1,stale,self.newcal)
        with self.assertRaises(ValueError):self.result.model.squared_distance(self.cal.left,self.cal.right,self.cal.context,source_version='obsolete')
        with self.assertRaises(ValueError):self.result.model.reserve_basis.setflags(write=True)
        # Distinct IDs do not make a repeatedly consumed source independent.
        dup=EffectBatch(self.new.left,self.new.right,self.new.context,self.new.effect_squared,tuple('different:'+i for i in self.new.evidence_ids),self.new.source_groups,VERSION)
        fresh=batch(48131,'fresh',anchor=1,new_axis=0)
        with self.assertRaises(ValueError):self.result.model.grow_anchor(1,dup,fresh)

if __name__=='__main__':unittest.main()
