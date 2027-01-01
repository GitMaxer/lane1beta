import unittest
import numpy as np
from nuisance_basis import fit_basis,capture,delta,evaluate
class Basis(unittest.TestCase):
 def test_two_direction_and_orthogonal_residual(self):
    z=np.eye(516)[:2];q,sv=fit_basis(np.stack([z[0],z[1],-z[0],-z[1]]))
    self.assertAlmostEqual(capture(z[0],q),1.)
    self.assertAlmostEqual(capture(np.eye(516)[3],q),0.)
 def test_rank_refusal(self):
    z=np.eye(516)[0]
    with self.assertRaises(RuntimeError):fit_basis(np.stack([z,z,z]))
 def test_matched_source_and_zero_refusal(self):
    a=dict(x=np.zeros(516),source='a',key='s',owner='o',motor='m',decoder='q',rows=[1,2]);b=dict(a)
    self.assertIsNone(delta(a,b))
    with self.assertRaises(RuntimeError):delta(a,dict(b,source='b'))
    self.assertIsNone(delta(a,dict(b,x=None)))
 def test_capture_is_not_amplitude(self):
    q=np.eye(516)[:2].T;x=np.eye(516)[0]
    a=dict(x=np.zeros(516),source='a',key='s',owner='o',motor='m',decoder='q',rows=[1,2]);b=dict(a,x=7*x)
    d,n=delta(a,b);self.assertAlmostEqual(n,7.);self.assertAlmostEqual(capture(d,q),1.)
 def test_unavailable_group_fails_without_imputation(self):
    arms=('0AB','A0B','AB0','0BA','B0A','BA0');rows={(2,k):dict(x=None,source='a',key='s',owner='o',motor='m',decoder='q',rows=[1,2],read_sha=None,score_sha='z',winner=None)for k in arms}
    q=np.eye(516)[:2].T;r=evaluate(dict(rows=rows),dict(bases=dict(timing=q,random=q,deranged=q)),(2,))[0]
    self.assertFalse(r['qualified']);self.assertIn('actual_event_or_nonzero_contrast_unavailable',r['reasons']);self.assertNotIn('timing_mean_capture',r)
if __name__=='__main__':unittest.main()
