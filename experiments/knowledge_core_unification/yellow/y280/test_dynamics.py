import unittest
import numpy as np
from .dynamics import contraction,Transition,evaluate,ANCHORS
class TestDynamics(unittest.TestCase):
    def test_contraction_interpolation(self):
        r=np.random.default_rng(42);A=r.normal(size=(8,8));B=r.normal(size=(8,8))
        X,_,_=contraction(A);Y,_,_=contraction(B)
        for t in (0,.25,.5,.75,1):self.assertLessEqual(np.linalg.norm((1-t)*X+t*Y,2),1+1e-12)
    def test_rollout_never_uses_future(self):
        r=np.random.default_rng(13);rows=[]
        for i in range(12):
            q=r.normal(size=8)
            for g in ANCHORS:rows.append(dict(gain=g,z=np.stack([q*(.8**j) for j in range(4)]),input=r.normal(size=4)))
        m=Transition(rows,'candidate',.01);self.assertLessEqual(max(m.norms),1+1e-12)
        row=rows[0];base=m.predict(row);copy={**row,'z':row['z'].copy()};copy['z'][1:]+=100
        np.testing.assert_array_equal(m.predict(copy),base)
        self.assertFalse(np.array_equal(m.predict(copy,True),m.predict(row,True)))
    def test_full_controls(self):
        r=np.random.default_rng(71);rows=[]
        for part,n in (('fit',12),('val',8),('gaincal',8),('held',8)):
            for i in range(n):
                q=r.normal(size=8);u=r.normal(size=4)
                for g in (ANCHORS if part in ('fit','val') else (.4,.5,.6,.7)[i%4:i%4+1]):
                    rows.append(dict(split=part,source=f'{part}:{i}',gain=g,z=np.stack([q*(1-g/4)**j for j in range(4)]),input=u))
        a=evaluate(rows);self.assertEqual(a['status'],'diagnostic');self.assertEqual(len(a['results']),10)
        self.assertLessEqual(max(a['results']['candidate']['anchor_operator_norms']),1+1e-12)
        self.assertEqual(evaluate(rows[:-1])['status'],'phase_refused')
if __name__=='__main__':unittest.main()
