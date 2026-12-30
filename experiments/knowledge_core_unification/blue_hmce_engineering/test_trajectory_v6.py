import dataclasses,unittest,copy
import numpy as np
from crossed_panel import inventory,source,composition_inventory
from trajectory_v6 import *
R=tuple(s for s in inventory()if s.split in ('fit','cal'))
Q=np.random.default_rng(42).normal(size=64).astype(np.float32)
class TestV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=RoleTrajectoryV6(TrajectoryConfig(enabled=True,allow_transport=True,seed=3643))
        for i,w in enumerate(balanced_windows(R)):cls.m.observe_window(w,i)
    def test_complement_windows(self):
        w=balanced_windows(R)
        self.assertEqual([len(x)for x in w],[48,48])
        self.assertFalse({s.raw for s in w[0]}&{s.raw for s in w[1]})
        for window in w:
            for g in range(4):
                rows=[s for s in window if s.group==g]
                self.assertEqual(len(rows),12)
                for i in range(7):self.assertEqual(sum(s.bits[i]for s in rows),6)
                self.assertEqual(sum(s.bits[0]^s.bits[3]for s in rows),6)
    def test_common_gate_and_first_window_abstains(self):
        m=RoleTrajectoryV6(TrajectoryConfig(enabled=True,allow_transport=True,seed=3643))
        a=list(balanced_windows(R))
        m.observe_window(a[0],0)
        self.assertFalse(m.summary()['common_gate']['qualified'])
        self.assertEqual(m.transport(R[0].raw,Q).vector_bytes,Q.tobytes())
        m.observe_window(a[1],1)
        self.assertTrue(m.summary()['common_gate']['qualified'])
        for axes in m.summary()['common_gate']['splits'].values():
            self.assertTrue(all(v['groups']>=2 and v['pairs']>=2 for v in axes.values()))
    def test_swap_antisymmetry_and_identity_stability(self):
        a,b=source(0,(0,)*7),source(0,(1,0,0,0,0,0,0))
        x,xa,xb=self.m.diagnostic(a.raw);y,ya,yb=self.m.diagnostic(b.raw)
        self.assertEqual(xa,ya[::-1])
        np.testing.assert_array_equal(xb['identity_common'],yb['identity_common'])
        np.testing.assert_array_equal(xb['role_contrast'],-yb['role_contrast'])
        np.testing.assert_array_equal(xb['directed_path'],-yb['directed_path'])
        self.assertGreater(1-unit(x)@unit(y),.15)
    def test_template_alias_exact_paraphrase_and_factor_specific(self):
        a=source(0,(0,)*7);x,xa,xb=self.m.diagnostic(a.raw)
        for i,k in ((1,'template'),(6,'alias'),(2,'context'),(3,'query'),(4,'quantitative'),(5,'categorical')):
            b=source(0,tuple(int(j==i)for j in range(7)))
            y,ya,yb=self.m.diagnostic(b.raw)
            self.assertEqual(xa,ya)
            if k in ('template','alias'):np.testing.assert_array_equal(x,y)
            elif k in ('context','query'):
                self.assertEqual([v for v in xb if not np.array_equal(xb[v],yb[v])],[k])
            else:
                self.assertTrue(all(np.array_equal(xb[v],yb[v])for v in ('identity_common','role_contrast','directed_path','query','context')))
                self.assertFalse(np.array_equal(x,y))
    def test_global_sham_intrinsic_equivalence(self):
        a,b=source(0,(0,)*7),source(0,(1,0,0,0,0,0,0))
        x,*_=self.m.diagnostic(a.raw);y,*_=self.m.diagnostic(b.raw)
        sx,*_=self.m.diagnostic(a.raw,mode='global_sham');sy,*_=self.m.diagnostic(b.raw,mode='global_sham')
        self.assertAlmostEqual(float(np.linalg.norm(x-y)),float(np.linalg.norm(sx-sy)),places=12)
        self.assertAlmostEqual(float(unit(x)@unit(y)),float(unit(sx)@unit(sy)),places=12)
    def test_native_boundary_controls_and_unknown_refusal(self):
        raw=R[0].raw
        a=self.m.transport(raw,Q,'candidate');b=self.m.transport(raw,Q,'global_sham');c=self.m.transport(raw,Q,'source_scramble');d=self.m.transport(raw,Q,'stock')
        self.assertEqual(a.chart,'qualified_common')
        for s in (a,b,c):
            self.assertAlmostEqual(s.angle,.25,places=6);self.assertAlmostEqual(s.norm,d.norm,places=6)
        self.assertEqual(d.vector_bytes,Q.tobytes());self.assertNotEqual(a.vector_bytes,b.vector_bytes)
        self.assertEqual(a.anchor_sha,b.anchor_sha)
        for raw in (source(4,(0,)*7).raw,b'invalid'):
            for mode in ('candidate','global_sham','source_scramble'):
                self.assertEqual(self.m.transport(raw,Q,mode).vector_bytes,Q.tobytes())
        self.assertEqual(RoleTrajectoryV6().transport(R[0].raw,Q).vector_bytes,Q.tobytes())
    def test_sidecar_exact_stock_and_extra_transport_optin(self):
        raw=R[0].raw
        a=self.m.transport(raw,Q)
        self.assertEqual(a.source_status,'qualified_common_sidecar')
        self.assertEqual(a.vector_bytes,Q.tobytes());self.assertEqual(a.angle,0.)
        self.assertEqual(a.geometry.shape,(64,))
        with self.assertRaises(ValueError):a.geometry[0]=42
        m=RoleTrajectoryV6(TrajectoryConfig(enabled=True,seed=3643))
        for i,w in enumerate(balanced_windows(R)):m.observe_window(w,i)
        b=m.transport(raw,Q,'candidate')
        self.assertEqual(b.source_status,'qualified_common_transport_disabled');self.assertEqual(b.vector_bytes,Q.tobytes())
        self.assertEqual(a.geometry_bytes,b.geometry_bytes)
    def test_config_64d_and_digest(self):
        with self.assertRaises(ValueError):TrajectoryLayout(identity_common=15)
        with self.assertRaises(ValueError):TrajectoryConfig(min_orientation_cos_distance=.05)
        l=TrajectoryLayout(identity_common=12,directed_path=16)
        m=RoleTrajectoryV6(TrajectoryConfig(enabled=True,layout=l,seed=3643))
        x,*_=m.diagnostic(R[0].raw);self.assertEqual(x.shape,(64,))
        self.assertNotEqual(m.config.digest,self.m.config.digest)
    def test_snapshot_verification(self):
        snap=self.m.snapshot()
        self.assertTrue(self.m.verify_snapshot(snap))
        changed=copy.deepcopy(snap);changed['sketches']['directed_path']['sign'][0]*=-1
        self.assertFalse(self.m.verify_snapshot(changed))
        self.assertFalse(snap['execution_permitted'])
    def test_transactional_source_leak(self):
        m=RoleTrajectoryV6(TrajectoryConfig(enabled=True,allow_transport=True,seed=3643))
        for i,w in enumerate(balanced_windows(R)):m.observe_window(w,i)
        old=m.summary()['model_sha']
        with self.assertRaises(ValueError):m.observe_window([dataclasses.replace(R[0],source_id='forged')],2)
        self.assertEqual(m.summary()['model_sha'],old)
if __name__=='__main__':unittest.main()
