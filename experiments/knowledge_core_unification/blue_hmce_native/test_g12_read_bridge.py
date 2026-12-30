import unittest,numpy as np
import g12_read_bridge as g
from g12_source_panel import inventory


def read(seed):
    r=np.random.default_rng(seed);u=g.unit(r.normal(size=64));b=g.unit(abs(r.normal(size=256)));p=g.unit(r.normal(size=128));return np.concatenate([u,u,b,p,[.001,.002,.003,.004]]).astype(np.float32)
def ob(s,y,owner='owner',row=2,event=True):return g.Observation(s.raw,owner,row,np.ones(64,np.float32)/8,y,event)
def pair(s,prior,current):return g.Pair(ob(s,prior,'prior'),ob(s,current))

class TestBridge(unittest.TestCase):
    def setUp(self):
        rows=inventory('A');self.a=rows[0];self.a1=rows[1];self.h=next(s for s in rows if g.route(s.raw)==g.route(self.a.raw)and s.template==2);self.other=next(s for s in rows if set(g.route(s.raw)[0]).isdisjoint(g.route(self.a.raw)[0])and g.route(s.raw)[1:]==g.route(self.a.raw)[1:]and s.template==0);self.y=read(13);self.x=read(14);self.c=g.fit(pair(self.a,self.y,self.x));self.d=g.fit(pair(self.other,read(16),read(17)));self.cs={c.key:c for c in (self.c,self.d)}
    def test_strict_shapes_and_exact_pair(self):
        with self.assertRaises(ValueError):g.Observation(self.a.raw,'x',2,np.zeros(63,np.float32),self.x,True)
        with self.assertRaises(ValueError):g.Pair(ob(self.a,self.y),ob(self.a,self.x,row=3))
    def test_fit_cal_scope(self):
        with self.assertRaises(ValueError):g.fit(pair(self.a1,self.y,self.x))
        with self.assertRaises(ValueError):g.calibrate(pair(self.h,self.y,self.x),self.c,self.cs,12)
    def test_source_geometry_only(self):
        o=ob(self.h,self.x);z,why=g.proposals(o,self.c,self.cs,9);self.assertIsNone(why)
        self.assertIsNotNone(z)
        for k in ('candidate','angle_sham','deranged'):
            y=z[k];self.assertTrue(np.array_equal(y[384:],self.x[384:]));self.assertTrue((y[128:384]>=0).all());self.assertLess(abs(g.norm(y)-g.norm(self.x)),2e-6)
            self.assertAlmostEqual(g.angle(y[:64],self.x[:64]),z['angle_u'],places=5)
            self.assertAlmostEqual(g.angle(y[128:384],self.x[128:384]),z['angle_binding'],places=5)
    def test_abstain_default_and_stale(self):
        o=ob(self.h,self.x);z,why=g.apply(o,self.cs,{},9);self.assertEqual(why,'local_CAL_unqualified');self.assertTrue(np.array_equal(z['candidate'],self.x))
        cal={self.c.key:(dict(qualified=True),ob(self.a1,self.x))}
        for o,why in [(ob(self.h,self.x,'foreign'),'stale_owner'),(ob(self.h,self.x,row=9),'no_witnessed_native_row_and_query_anchor'),(ob(self.h,self.x,event=False),'native_event_or_block_unavailable'),(ob(inventory('B')[0],self.x),'unseen_source_route')]:
            z,reason=g.apply(o,self.cs,cal,9);self.assertEqual(reason,why);self.assertTrue(np.array_equal(z['candidate'],self.x))
    def test_actual_zero_and_no_deranged(self):
        z,reason=g.proposals(ob(self.h,self.x),self.c,{self.c.key:self.c},9);self.assertIsNone(z);self.assertEqual(reason,'matched_deranged_residual_unavailable')
        z,reason=g.proposals(ob(self.h,np.zeros(516,np.float32)),self.c,self.cs,9);self.assertIsNone(z);self.assertEqual(reason,'native_event_or_block_unavailable')
    def test_no_mutation(self):
        a=self.x.copy();o=ob(self.h,a);a[0]=5;self.assertNotEqual(o.read[0],5);self.assertFalse(o.read.flags.writeable);self.assertFalse(self.c.delta_u.flags.writeable)

if __name__=='__main__':unittest.main()
