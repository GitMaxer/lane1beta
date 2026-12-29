import unittest
import numpy as np
from chart_kernel import fit_krr,predict_krr,run as kernel_run
from chart_multiview import run as multi_run
from chart_anchor_evidence import run as anchor_run
from chart_corruption import damage,ev
from chart_group_calibration import group_threshold,run as group_run

class Extended(unittest.TestCase):
    def test_kernel_training_only_and_finite(self):
        x=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        t=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        m=fit_krr(x,t,1.,.1)
        p=predict_krr(m,np.array([[.2,.3],[.7,.8]]))
        self.assertTrue(np.all(np.isfinite(p)))
        r=kernel_run(2473,'nonlinear')
        for v in r['models'].values():self.assertLessEqual(v['cal_fpr'],.01)
    def test_same_view_control(self):
        r=multi_run(2579,'nonlinear')
        self.assertEqual(r['1_cross_average'],r['1_repeat_average'])
        self.assertGreater(r['7_cross_average']['top1'],r['1_cross_average']['top1'])
    def test_anchor_only_does_not_depend_on_suffix(self):
        r=anchor_run(2657,'nonlinear')
        for n in (1,3,6):
            self.assertEqual(r[f'{n}_repeat_anchor_only'],r[f'{n}_cross_anchor_only'])
    def test_damage_keeps_base(self):
        s=np.arange(64,dtype=float).reshape(16,2,2)
        d,b=damage(s,.5,9)
        np.testing.assert_array_equal(s[:,0],d[:,0])
        self.assertEqual(len(b),8)
        self.assertTrue(np.all(np.any(s[list(b),1]!=d[list(b),1],axis=1)))
    def test_conformal_order_stat(self):
        t,b=group_threshold(np.arange(256.))
        self.assertEqual(t,1.);self.assertAlmostEqual(b,2/257)
        t,b=group_threshold(np.arange(16.))
        self.assertEqual(t,-np.inf);self.assertEqual(b,0.)
    def test_group_calibration_and_alias_negative(self):
        r=group_run(2819,'additive')
        g=r['virtual_mean_source_group']
        self.assertLessEqual(g['formal_marginal_bound'],.01)
        self.assertEqual(g['alias_source_accept'],1.)
        self.assertGreater(g['known_correct_accepted'],.9)
if __name__=='__main__':unittest.main()
