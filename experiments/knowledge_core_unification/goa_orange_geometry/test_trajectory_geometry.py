import unittest
import numpy as np
from .trajectory_geometry import (ObservedTrajectory,TrajectoryEncoder,GEOMETRY_MODES,CONTROL_MODES,EXPLORATORY_MODES,
    sample_path,common_features,_legendre_projection,_extra,device_invariant_channels,assert_actor_disjoint,fit_digest)


def make(seed,source,group,version='sensor-v1',n=40):
    rng=np.random.default_rng(seed);x=rng.normal(size=(n,6));t=np.linspace(0,1.3,n)
    return ObservedTrajectory(source,group,version,t,x)


class TrajectoryTests(unittest.TestCase):
    def test_explicit_clock_and_source_guard(self):
        x=np.ones((4,6))
        with self.assertRaises(ValueError):ObservedTrajectory('s','g','v',[0,1,1,2],x)
        with self.assertRaises(ValueError):ObservedTrajectory('s','g','v',[0,1,2,np.nan],x)
        with self.assertRaises(ValueError):ObservedTrajectory('s','g','v',[0,1,2,3],np.full((4,6),np.inf))
        a=make(1,'a','actor');b=make(2,'b','actor')
        with self.assertRaises(ValueError):assert_actor_disjoint([a],[b])
        enc=TrajectoryEncoder.fit([a,b],'clock_chords',14)
        with self.assertRaises(ValueError):enc.encode(make(3,'c','other',version='stale'))
        with self.assertRaises(ValueError):a.signal.setflags(write=True)

    def test_arc_retiming_does_not_invent_clock(self):
        x=np.zeros((5,6));x[:,0]=[0,1,1,.2,0];x[:,1]=[0,0,2,.8,0]
        a=np.array([0.,.2,.5,.75,1.]);b=np.array([0.,.01,.2,.4,1.])
        for mode in ('arc_chords','arc_multiscale','arc_segment_centroids'):
            np.testing.assert_allclose(_extra(x,a,4,mode),_extra(x,b,4,mode),atol=2e-15)
        self.assertGreater(float(np.linalg.norm(_extra(x,a,4,'clock_chords')-_extra(x,b,4,'clock_chords'))),.1)
        np.testing.assert_array_equal(common_features(x,a),common_features(x,b))
        # Nontrivial ordered closed loop reversed. Richer segment descriptor
        # distinguishes, but the minimal half-contrast is not injective.
        self.assertGreater(float(np.linalg.norm(_extra(x,a,4,'arc_chords')-_extra(x[::-1],a,4,'arc_chords'))),.1)
        np.testing.assert_allclose(_extra(x,a,1,'arc_chords'),_extra(x[::-1],a,1,'arc_chords'),atol=1e-14)
        z=np.repeat(x[[0]],5,axis=0);p=sample_path(z,a,np.linspace(0,1,32),'arc')
        np.testing.assert_array_equal(p,np.repeat(z[[0]],32,axis=0))

    def test_continuous_projection_invariant_to_segment_subdivision(self):
        r=make(5,'a','g',n=9);x=r.signal;t=r.times
        mid=(x[1:]+x[:-1])/2;tm=(t[1:]+t[:-1])/2
        y=np.empty((2*len(x)-1,6));u=np.empty(2*len(t)-1);y[::2]=x;y[1::2]=mid;u[::2]=t;u[1::2]=tm
        np.testing.assert_allclose(_legendre_projection(x,t,4),_legendre_projection(y,u,4),atol=1e-14)
        for kind in ('clock','arc'):np.testing.assert_allclose(sample_path(x,t,np.linspace(0,1,45),kind),sample_path(y,u,np.linspace(0,1,45),kind),atol=3e-15)
        for mode in EXPLORATORY_MODES:np.testing.assert_allclose(_extra(x,t,4,mode),_extra(y,u,4,mode),atol=3e-15)

    def test_equal_budget_common_and_shuffle_only_extra(self):
        fit=[make(i,f'e{i}',f'actor{i//3}') for i in range(60)]
        query=make(987,'q','held')
        for width in (14,32):
            reference=None
            for mode in GEOMETRY_MODES+CONTROL_MODES+EXPLORATORY_MODES:
                enc=TrajectoryEncoder.fit(fit,mode,width,seed=701)
                z=enc.encode(query)
                self.assertEqual(z.shape,(width,));self.assertTrue(np.all(np.isfinite(z)))
                if reference is None:reference=z[:8]
                else:np.testing.assert_array_equal(z[:8],reference)
                self.assertEqual(enc.fit_sha256,fit_digest(fit))
                if mode in ('raw_pca','raw_random'):self.assertGreater(enc.operator_numeric_nbytes,48)
                elif mode!='raw_full':self.assertEqual(enc.operator_numeric_nbytes,48)
            enc=TrajectoryEncoder.fit(fit,'clock_chords',width)
            z=enc.encode(query);s=enc.encode(query,shuffle_seed=8)
            np.testing.assert_array_equal(z[:8],s[:8]);self.assertGreater(float(np.linalg.norm(z[8:]-s[8:])),.1)

    def test_device_scalar_views_rotation_invariant(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(40,6));x[:,2]+=2
        q=np.linalg.qr(rng.normal(size=(3,3)))[0];q[:,-1]*=np.linalg.det(q)
        y=np.c_[x[:,:3]@q,x[:,3:]@q]
        np.testing.assert_allclose(device_invariant_channels(x),device_invariant_channels(y),atol=2e-15)
        with self.assertRaises(ValueError):device_invariant_channels(np.zeros((10,6)))

if __name__=='__main__':unittest.main()
