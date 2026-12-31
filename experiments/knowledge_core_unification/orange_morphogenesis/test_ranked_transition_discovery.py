import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .ranked_transition_discovery import PROJECTORS,RANKS,RankedTransitionDiscovery,fit_variance,likelihood_scores
def data(seed,index,prefix,n=12):
    rng=np.random.default_rng(seed);result=[]
    for i in range(n):
        X=PROJECTORS[index]@rng.normal(size=(6,6))+.06*rng.normal(size=(6,6))
        for a,v in zip(ACTIONS,X):
            s=f'{prefix}:{i}:{a}';result.append(MeasuredDelta(s,f'{prefix}:{i}',a,sha256(s.encode()).hexdigest(),tuple(map(float,v))))
    return result
class TestRankedDiscovery(unittest.TestCase):
    def test_projectors_and_gaussian_score(self):
        self.assertEqual(len(PROJECTORS),75);np.testing.assert_allclose(PROJECTORS@PROJECTORS,PROJECTORS,atol=1e-14)
        np.testing.assert_allclose(np.trace(PROJECTORS,axis1=1,axis2=2),RANKS)
        rng=np.random.default_rng(42);X=rng.normal(size=(13,6,6));Y=rng.normal(size=(9,6,6));params=fit_variance(X);li,lo,base=params;got=likelihood_scores(Y[None],params)[0]
        for j in (0,59,60,74):
            direct=[]
            for c in range(6):
                C=lo[j,c]*np.eye(6)+(li[j,c]-lo[j,c])*PROJECTORS[j];z=Y[:,:,c];S=z.T@z/len(z)
                direct.append(-.5*(np.linalg.slogdet(C)[1]-6*np.log(base[c])+np.trace(np.linalg.solve(C,S))-np.trace(S)/base[c]))
            self.assertAlmostEqual(got[j],np.mean(direct),places=11)
    def test_rank2_and_rank3(self):
        for j in (13,68):
            f=data(23,j,'f');c=data(24,j,'c');m=RankedTransitionDiscovery(f,c,seed=400,repetitions=127)
            r=m.read(expected_lease=m.pin());self.assertIsNotNone(r);self.assertEqual(r.rank,int(RANKS[j]));self.assertEqual(r.projector,tuple(PROJECTORS[j].ravel()));self.assertEqual(len(r.inverse_pairs),3);self.assertEqual(len(r.anonymous_edges),6 if r.rank==2 else 0)
            self.assertTrue(m.verify(r,expected_lease=m.pin()));self.assertFalse(m.verify(replace(r,rank=float(r.rank)),expected_lease=m.pin()))
            m.withdraw(f[0].source,expected_lease=m.pin(),expected_source=f[0].pin());self.assertFalse(m.verify(r,expected_lease=m.pin()))
    def test_zero_and_overlap(self):
        f=data(23,0,'f');c=data(24,0,'c')
        with self.assertRaises(ValueError):RankedTransitionDiscovery(f,f,seed=400)
        m=RankedTransitionDiscovery([replace(x,values=(0.,)*6)for x in f],[replace(x,values=(0.,)*6)for x in c],seed=400,repetitions=63)
        self.assertIsNone(m.read(expected_lease=m.pin()))
