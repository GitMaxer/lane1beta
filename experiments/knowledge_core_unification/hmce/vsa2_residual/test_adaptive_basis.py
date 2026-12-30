"""Admission, calibration diversity and source split controls."""
import unittest
import numpy as np
from .adaptive_basis import select_theta
from .adaptive_benchmark import evaluate_adaptive, recovery
from .benchmark import pairs, orthogonal
from .residual_operator import Pair, Memory


class AdaptiveBasisTests(unittest.TestCase):
    def test_driver_controls(self):
        n=right=wrong=denied=0
        for s in (814081,814087):
            for w in (256,512):
                row=evaluate_adaptive(s,w)
                self.assertFalse(row['null_admitted'])
                for v in row['rows']:
                    if v['chosen'] is not None:
                        self.assertEqual(v['chosen'],v['true_rank'])
                        self.assertTrue(v['model_qualified'])
                        n+=1
                    right+=v['correct'];wrong+=v['wrong'];denied+=v['refused']
                r=recovery(s,w)
                self.assertIsNone(r['initial_rank'])
                self.assertIsNone(r['repeat_rank'])
                self.assertEqual((r['diverse_rank'],r['correct'],r['wrong'],r['refused']),(16,24,0,0))
        self.assertEqual((n,right,wrong,denied),(15,360,0,24))

    def test_rank_source_split_and_no_signal(self):
        rng=np.random.default_rng(814097);width=256;rank=4
        u=np.linalg.qr(rng.normal(size=(width,rank)))[0]
        fit=pairs(rng,u,orthogonal(rng,rank),'a','fit','fit',16)
        sel=pairs(rng,u,orthogonal(rng,rank),'a','sel','sel',16)
        ch=select_theta(width,(2,4,8),fit,sel)
        self.assertEqual(ch.theta.rank,4)
        self.assertIsNone(Memory(ch.theta).acquire(sel[0]))
        with self.assertRaises(ValueError):select_theta(width,(2,4,8),fit,fit)
        with self.assertRaises(ValueError):select_theta(width,(2,4,8),fit,sel,prior_selection=sel)
        alias=Pair('a','sel','new-g','new-s',0,fit[0].x,sel[0].y)
        with self.assertRaises(ValueError):select_theta(width,(2,4,8),fit,[alias]+sel[1:])
        with self.assertRaises(ValueError):select_theta(width,(2,4,4),fit,sel)
        no=[Pair(p.context,p.role,p.group,p.source,p.revision,p.x,p.x) for p in fit]
        self.assertEqual(select_theta(width,(2,4,8),no,sel).status,'no_residual_evidence')


if __name__=='__main__':unittest.main()
