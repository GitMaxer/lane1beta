import unittest,numpy as np
from .benchmark_kit_online_angular_memory import windows
from .benchmark_kit_angular_hypotheses import source_neighbors,distribution
class AngularWindowMemoryTests(unittest.TestCase):
    def test_future_suffix_cannot_change_first_cue(self):
        t=np.arange(0.,2.,.01);r=dict(id='a',group='g',time=t,angles=np.zeros((len(t),44)),rotation=np.zeros((len(t),3)))
        modified=dict(r,rotation=r['rotation'].copy(),angles=r['angles'].copy())
        modified['rotation'][t>=.5,2]=t[t>=.5]-.5
        modified['angles'][t>=.5]=1.
        a,y,b,*_=windows([r]);c,z,d,*_=windows([modified])
        np.testing.assert_array_equal(a[0],c[0]);np.testing.assert_array_equal(b[0],d[0]);self.assertNotEqual(y[0],z[0])
    def test_one_vote_per_source_and_probability_normalized(self):
        q=np.array([[1.,0.]]);fit=np.array([[1.,0.],[1.,0.],[.9,.1],[0.,1.]])
        targets=np.array([1.,-1.,-1.,0.]);idx,s=source_neighbors(q,fit,np.array(['a','a','b','c']))
        np.testing.assert_array_equal(idx,[[0,2,3]])
        p,y,_,_=distribution(idx,s,targets,3,.1)
        np.testing.assert_allclose(p.sum(1),1.);self.assertGreater(p[0,2],p[0,0])
        idx2,s2=source_neighbors(q,np.vstack([fit[0],fit]),np.array(['a','a','a','b','c']))
        p2,y2,_,_=distribution(idx2,s2,np.r_[1.,targets],3,.1)
        np.testing.assert_array_equal(p,p2);np.testing.assert_array_equal(y,y2)
    def test_multichannel_prediction_uses_no_future_raw_frames(self):
        from .benchmark_kit_multichannel_effect_field import records
        t=np.arange(0.,2.,.01);r=dict(id='a',group='g',time=t,angles=np.zeros((len(t),44)),rotation=np.zeros((len(t),3)),position=np.zeros((len(t),3)))
        modified=dict(r,rotation=r['rotation'].copy(),angles=r['angles'].copy(),position=r['position'].copy())
        modified['rotation'][t>=.5,2]=t[t>=.5]-.5
        modified['angles'][t>=.5,0]=2*(t[t>=.5]-.5)
        modified['position'][t>=.5,0]=500*(t[t>=.5]-.5)
        a,y,b,*_=records([r]);c,z,d,*_=records([modified])
        np.testing.assert_array_equal(a[0],c[0]);np.testing.assert_array_equal(b[0],d[0]);self.assertEqual(y.shape[-1],47);self.assertGreater(np.linalg.norm(y[0]-z[0]),0.)
