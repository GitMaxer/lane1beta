"""Fixed Pareto geometry and exact native tiny writer controls. No live owner mutations."""
import json,os,sys,unittest
from pathlib import Path
import numpy as np
import torch

P66=Path(os.environ.get("P66_DIR",str(Path(__file__).resolve().parent.parent/"purple_adaptive_global_credit_v66")))
sys.path.insert(0,str(P66))
from credit import EOS,V,angle,apply_matched,protect
from pareto import (rivals,propose,minnorm_feasibility,MIN_DIRECTION_GAIN)
from replay_p70 import pair_compare

class FeasibilityTests(unittest.TestCase):
    def test_joint_min_norm(self):
        z,c=minnorm_feasibility(np.eye(2),np.array([.2,.3]))
        self.assertEqual(c["status"],"FEASIBLE")
        self.assertAlmostEqual(c["required_norm"],(0.13)**.5)
        self.assertAlmostEqual(c["lower_bound"],c["required_norm"])
        self.assertAlmostEqual(np.linalg.norm(z),1.)
        self.assertTrue(np.all(z>=np.array([.2,.3])))
    def test_individually_possible_but_joint_budget_impossible(self):
        z,c=minnorm_feasibility(np.eye(2),np.array([.8,.8]))
        self.assertIsNone(z);self.assertEqual(c["status"],"INFEASIBLE_UNIT_BUDGET")
        self.assertGreater(c["lower_bound"],1)
        self.assertAlmostEqual(c["lower_bound"],(1.28)**.5)
    def test_zero_tangent(self):
        z,c=minnorm_feasibility(np.array([[0.,0.],[1,0]]),np.array([.1,.2]))
        self.assertIsNone(z);self.assertEqual(c["status"],"INFEASIBLE_ZERO_TANGENT")
    def test_conflict_never_fabricates_solution(self):
        z,c=minnorm_feasibility(np.array([[1.,0.],[-1.,0.]]),np.array([.3,.3]))
        self.assertIsNone(z);self.assertNotEqual(c["status"],"FEASIBLE")
    def test_duplicate_constraints(self):
        z,c=minnorm_feasibility(np.array([[1.,0.],[1.,0.],[0.,1.]]),np.array([.1,.4,.2]))
        self.assertEqual(c["status"],"FEASIBLE")
        self.assertAlmostEqual(c["required_norm"],(.2)**.5)
        self.assertTrue(np.all(np.array([[1,0],[1,0],[0,1]])@z>=np.array([.1,.4,.2])))
    def test_invalid_finite_and_positive(self):
        for a,b in [(np.eye(2),[-.1,.2]),(np.eye(2),[.1]),([[float('nan'),0]],[.1])]:
            with self.assertRaises(ValueError):minnorm_feasibility(a,b)

class ProposalTests(unittest.TestCase):
    def setup_scores(self):
        s=torch.zeros(V);s[5]=.5;s[EOS]=.8;s[20]=.7;s[21]=.6;s[22]=.59
        return s
    def test_full_rivals(self):
        s=self.setup_scores()
        self.assertEqual(rivals(s,5),[EOS,20,21,22])
        self.assertEqual(rivals(s,EOS),[20,21,22])
    def test_all_rival_pareto_direction(self):
        s=self.setup_scores();t=5;rs=rivals(s,t)
        e=-torch.softmax(s,dim=0);e[t]+=1
        c,h,m=propose(e,t,rs,-.3,excluded=(1000,))
        self.assertEqual(m["status"],"FEASIBLE");self.assertIsNotNone(c)
        self.assertAlmostEqual(float(e.double().norm()),float(c.double().norm()),places=6)
        self.assertAlmostEqual(angle(e,c),angle(e,h),places=6)
        for r in rs:
            gain=float((c[t].double()-c[r].double())-(e[t].double()-e[r].double()))/float(e.double().norm())
            self.assertGreaterEqual(gain,MIN_DIRECTION_GAIN-2e-7)
            self.assertGreater(float(c[t]-c[r]),float(h[t]-h[r]))
        self.assertNotIn(1000,m["sham_support"])
    def test_high_margin_no_turn(self):
        s=self.setup_scores();t=EOS;rs=rivals(s,t);e=-torch.softmax(s,0);e[t]+=1
        c,h,m=propose(e,t,rs,.5)
        self.assertIsNone(c);self.assertTrue(torch.equal(h,e));self.assertEqual(m["status"],"NO_LOW_MARGIN_TURN")
    def test_aligned_first_contrast_infeasible_at_angle(self):
        t=5;r=EOS
        e=torch.zeros(V);e[t]=1.;e[r]=-1.
        c,h,m=propose(e,t,[r,20,21,22],-.3)
        self.assertIsNone(c);self.assertIn(m["status"],("INFEASIBLE_UNIT_BUDGET","INFEASIBLE_ZERO_TANGENT"))
        self.assertGreater(angle(e,h),0.)
    def test_actual_native_writer_protected_match(self):
        from ziwago.cortex.spiking_language import _update_projector
        W=torch.zeros((4,V));W[0,10]=2.;W[1,6]=1.;W[1,EOS]=2.;W[1,20]=.8;W[1,21]=.6
        x=torch.tensor([1.,2.,3.,0.]);a=[{"read":torch.tensor([1.,0.,0.,0.])}]
        s=x@W;t=5;rs=rivals(s,t);e=-torch.softmax(s,dim=0);e[t]+=1
        stock=W.clone();_,dose=_update_projector(stock,x,e,.1);p,_=protect(x,a)
        c,h,m=propose(e,t,rs,float(s[t]-s[rs[0]]));self.assertEqual(m["status"],"FEASIBLE")
        pp=[]
        for err in (e,c,h):
            w,b=apply_matched(W,p,err,.1,dose,_update_projector);self.assertTrue(b["qualified"])
            self.assertTrue(torch.equal(a[0]["read"]@w,a[0]["read"]@W))
            pp.append(x@w)
        for j in rs:self.assertGreater(float(pp[1][t]-pp[1][j]),float(pp[0][t]-pp[0][j]))
    def test_true_global_can_fail_fixed_only(self):
        c={"fixed_margins":{"1":1.1,"2":.9},"global_margin":-.3,"non_eos_margin":-.3,"eos_margin":1.1,"winner":7}
        b={"fixed_margins":{"1":1.0,"2":.8},"global_margin":-.2,"non_eos_margin":-.2,"eos_margin":1.0,"winner":7}
        z=pair_compare(c,b,5);self.assertTrue(z["all_fixed_strictly_better"]);self.assertFalse(z["true_all_strictly_better"])

if __name__=="__main__":unittest.main()
