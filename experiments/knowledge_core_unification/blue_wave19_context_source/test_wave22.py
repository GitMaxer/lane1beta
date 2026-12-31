import unittest
import numpy as np
from .wave22_class_control import candidates,select
from .wave22_guard import evaluate_gate
from .wave22_uncertainty import conformal_quantile,metrics
from ..blue_wave18_ca3_source_gate.gate import Witness
from ..blue_wave18_ca3_source_gate.compatible import select as tv_select
from ..blue_wave17_hypergraph.native_candidate import hasharray

class Control(unittest.TestCase):
    def setUp(self):
        self.pin='1'*64;self.bank={i:np.eye(64)[i].tolist() for i in range(3)}
        pp=((.99,.005,.005),(.005,.99,.005),(.005,.005,.99))
        self.w={i:Witness(i,hasharray(self.bank[i]),p,('source-'+str(i),),self.pin,3)for i,p in enumerate(pp)}
    def test_confident_equivalence(self):
        p=(.006,.988,.006);q=np.eye(64)[1]
        a=candidates(self.w,self.bank,p,self.pin);b=candidates(self.w,self.bank,p,self.pin,class_only=True)
        self.assertEqual(list(a),list(b))
        params=(self.w,self.bank,0,self.w[0].pole_sha,p,self.pin,q)
        self.assertEqual(select(*params),tv_select(*params))
    def test_ambiguous_distribution_not_equivalent(self):
        p=(.01,.60,.39)
        self.assertEqual(list(candidates(self.w,self.bank,p,self.pin)),[])
        self.assertEqual(list(candidates(self.w,self.bank,p,self.pin,class_only=True)),[1])
    def test_stale_bank_fails_closed(self):
        bank=dict(self.bank);bank[1]=np.eye(64)[3].tolist()
        with self.assertRaises(ValueError):candidates(self.w,bank,(.01,.98,.01),self.pin,class_only=True)
    def test_unqualified_row(self):
        r=select(self.w,self.bank,0,'bad',(.005,.99,.005),self.pin,np.eye(64)[1]);self.assertEqual(r.status,'unqualified');self.assertIsNone(r.row)

class Guard(unittest.TestCase):
    def make(self,cal=2,old=12,eos=True):
        return {'rows':[dict(case_id=str(i),family_id='cal_form'if i<4 else 'old_form',completed_correct=(i<cal if i<4 else i-4<old),learned_eos=eos)for i in range(19)]}
    def test_improvement(self):self.assertEqual(evaluate_gate(self.make(),self.make(3))['selected'],'residual')
    def test_old_loss(self):self.assertEqual(evaluate_gate(self.make(),self.make(4,11))['selected'],'stock')
    def test_eos_loss(self):self.assertEqual(evaluate_gate(self.make(),self.make(4,eos=False))['selected'],'stock')
    def test_no_gain(self):self.assertEqual(evaluate_gate(self.make(4),self.make(4))['selected'],'stock')
    def test_low_cal(self):self.assertEqual(evaluate_gate(self.make(1),self.make(2))['selected'],'stock')

class Uncertainty(unittest.TestCase):
    def test_quantile_finite_sample(self):
        p=np.tile([.9,.05,.05],(10,1));q=conformal_quantile(p,np.zeros(10,dtype=int));self.assertAlmostEqual(q,.1)
        m=metrics(p,np.zeros(10,dtype=int),q);self.assertEqual(m['covered'],10);self.assertEqual(m['singleton_correct'],10)
    def test_small_sample_honest(self):
        p=np.array([[.9,.05,.05],[.05,.9,.05]]);self.assertEqual(conformal_quantile(p,np.array([0,1])),1.)
if __name__=='__main__':unittest.main()
