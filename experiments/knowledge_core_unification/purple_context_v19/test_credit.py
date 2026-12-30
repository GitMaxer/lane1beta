import unittest,torch
from credit import Bank,direction
def key(i=0,pos=0):
    return ("scope","giver","person","Mia",str(i),"partner",pos)
class Tests(unittest.TestCase):
    def setUp(self):
        self.x=torch.tensor([1.,2.,3.]);self.a=torch.tensor([1.,0.,0.]);self.b=torch.tensor([0.,1.,0.])
    def test_exact_stock_and_protection(self):
        for mode in ("stock","hard","dose"):
            y,r=direction(self.x,[self.a,self.b],mode)
            if mode=="stock":self.assertIs(y,self.x)
            elif mode=="hard":self.assertLess(float((torch.stack([self.a,self.b])@y).abs().max()),1e-6)
            self.assertLessEqual(r["norm_ratio"],1.500003)
    def test_hard_dose_norm_match(self):
        y,r=direction(self.x,[self.a,self.b],"hard");z,t=direction(self.x,[self.a,self.b],"dose")
        self.assertAlmostEqual(float(y.norm()),float(z.norm()),places=6)
        self.assertGreater(float(torch.dot(z,self.a)),0.)
    def test_zero_residual_no_invention(self):
        for mode in ("hard","dose"):
            y,r=direction(self.a,[self.a],mode)
            self.assertEqual(y.count_nonzero().item(),0)
    def test_duplicate_rank(self):
        y,r=direction(self.x,[self.a,self.a],"hard");self.assertEqual(r["rank"],1)
    def test_invalid_finite(self):
        for x in (torch.tensor([float("nan"),1.]),torch.zeros(3),self.x.double()):
            with self.assertRaises(RuntimeError):direction(x,[],"hard")
    def test_pending_not_used_until_actual_capture(self):
        b=Bank();self.assertEqual(b.propose(key(),"source-A",5,self.x,True),"pending")
        self.assertEqual(b.select(7,lambda a:True),[])
        self.assertEqual(b.commit(lambda a:True)["admitted"],1)
        self.assertEqual(len(b.select(7,lambda a:True)),1)
    def test_refused_capture_discards(self):
        b=Bank();b.propose(key(),"source-A",5,self.x,True)
        self.assertEqual(b.commit(lambda a:False),dict(admitted=0,refused=1,active=0))
    def test_qualified_current_and_teacher_exclusion(self):
        b=Bank();b.propose(key(),"source-A",5,self.x,True);b.commit(lambda a:True)
        self.assertEqual(b.select(5,lambda a:True),[])
        self.assertEqual(b.select(7,lambda a:False),[])
        self.assertEqual(len(b.select(7,lambda a:True)),1)
    def test_canonical_position_wrapper_and_conflict(self):
        b=Bank();self.assertEqual(b.propose(key(),"wrapper-1",5,self.x,True),"pending")
        self.assertEqual(b.propose(key(),"wrapper-2",5,self.x,True),"existing")
        with self.assertRaises(RuntimeError):b.propose(key(),"wrapper-2",6,self.x,True)
        self.assertEqual(b.propose(key(pos=2),"wrapper-2",6,self.x,True),"pending")
    def test_cap_no_eviction_and_no_unqualified(self):
        b=Bank(1);self.assertEqual(b.propose(key(),"s0",5,self.x,False),"not_qualified")
        self.assertEqual(b.propose(key(),"s0",5,self.x,True),"pending");b.commit(lambda a:True)
        self.assertEqual(b.propose(key(1),"s1",6,self.x,True),"cap")
        self.assertEqual(list(b.active),[key()])
    def test_close_releases(self):
        b=Bank();b.propose(key(),"s0",5,self.x,True);b.close()
        self.assertEqual(b.pending,{})
        with self.assertRaises(RuntimeError):b.select(8,lambda a:True)
if __name__=="__main__":unittest.main()
