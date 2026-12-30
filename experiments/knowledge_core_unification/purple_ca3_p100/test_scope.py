import unittest,torch
from scope_completion import OrderedCompletion,Scope,observed_scope,Bank,FIELDS
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks

A='Record: Ada folds before Bo. Report the badge of the actor before.'
B='Record: Bo folds before Ada. Report the badge of the actor before.'
A2='For Ada folds before Bo. Which badge belongs to the initial actor?'
AF='Record: Ada folds before Bo. Report the badge of the actor after.'
BAD='Record: Ada folds before Bo. Record: Bo folds before Ada. Report the badge of the actor before.'
UNKNOWN='Record: Ada folds before Bo. Give the badge of the auditor.'
Q=torch.nn.functional.normalize(torch.arange(1,65,dtype=torch.float32),dim=0)
Qrev=torch.nn.functional.normalize(Q+torch.nn.functional.one_hot(torch.tensor(0),64)*.001,dim=0)
FAR=-Q
class ScopeTests(unittest.TestCase):
    def stage(self,limit=4096,source_only=False):
        s=OrderedCompletion('owner',limit=limit,source_only=source_only)
        self.assertEqual(s.observe(A,'a',Q,[12,31],[49],1.).status,'APPEND')
        return s
    def test_order_and_role(self):
        a,b,af=(observed_scope('owner',x)for x in(A,B,AF))
        self.assertEqual(a,observed_scope('owner',A2));self.assertNotEqual(a,b);self.assertNotEqual(a,af)
        self.assertIsNone(observed_scope('owner',BAD));self.assertIsNone(observed_scope('owner',UNKNOWN))
    def test_reverse_distinct_stock_merges(self):
        s=self.stage();x=s.observe(B,'b',Qrev,[31,12],[51],1.)
        self.assertEqual(x.status,'APPEND');self.assertEqual(x.row,1)
        n=Bank();self.assertEqual(ReadoutBanks._imprint_ca3_pole(n,Q,[12,31],[49],1.),0)
        self.assertEqual(ReadoutBanks._imprint_ca3_pole(n,Qrev,[31,12],[51],1.),0)
        self.assertTrue(torch.equal(n.w_ca3_attractors[0],s.bank.w_ca3_attractors[0]))
    def test_duplicate_and_conflict(self):
        s=self.stage();old=s.bank.digest()
        self.assertEqual(s.observe(A,'a',Q,[12,31],[49],1.).status,'DUPLICATE')
        self.assertEqual(s.observe(A,'a',Q,[12,31],[50],1.).status,'REFUSE')
        self.assertEqual(s.bank.digest(),old)
    def test_new_same_scope_near_merge_and_far_refusal(self):
        s=self.stage();self.assertEqual(s.observe(A2,'new',Qrev,[12,31],[49],1.).status,'MERGE')
        old=s.bank.digest();self.assertEqual(s.observe(A,'far',FAR,[12,31],[49],1.).status,'REFUSE')
        self.assertEqual(s.bank.digest(),old)
    def test_unrelated_old_row_exact(self):
        s=self.stage();old=[getattr(s.bank,k)[0].clone()for k in FIELDS[:3]]
        s.observe(B,'b',Qrev,[31,12],[51],1.)
        self.assertTrue(all(torch.equal(t,getattr(s.bank,k)[0])for t,k in zip(old,FIELDS[:3])))
    def test_capacity_no_overwrite(self):
        s=self.stage(limit=1);old=s.bank.digest()
        self.assertEqual(s.observe(B,'b',Qrev,[31,12],[51],1.).reason,'capacity')
        self.assertEqual(s.bank.digest(),old)
    def test_exact_native_cleanup_and_threshold(self):
        s=self.stage();s.observe(B,'b',Qrev,[31,12],[51],1.);before=s.bank.digest()
        sdr=s.bank._compute_cortical_sdr2048([12,31],normalize=False)
        d=s.cleanup(A,Q,sdr);native=Bank(s.bank,[0]);p,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(native,Q,sdr)
        self.assertEqual(d.row,0);self.assertEqual(d.score,info[0][0]);self.assertTrue(torch.equal(d.vector,p))
        self.assertEqual(ReadoutMath.resolve_episode_pole(s.bank,d.vector)[0],0)
        far=s.cleanup(A,-Q,torch.zeros(2048));self.assertEqual(far.status,'NO_MATCH')
        self.assertEqual(ReadoutMath.resolve_episode_pole(s.bank,-Q)[0],None)
        self.assertEqual(before,s.bank.digest())
    def test_wrong_owner_scope_and_compound_refuse(self):
        s=self.stage();sdr=s.bank._compute_cortical_sdr2048([12,31],normalize=False)
        for kwargs in ({'owner':'other'},{'claimed_scope':observed_scope('owner',B)},{'claimed_scope':observed_scope('owner',AF)}):
            self.assertEqual(s.cleanup(A,Q,sdr,**kwargs).status,'REFUSE')
        for p in (B,BAD,UNKNOWN,AF):
            self.assertEqual(s.cleanup(p,Q,sdr).status,'REFUSE')
    def test_source_only_arm_no_response_key(self):
        a=self.stage(source_only=True);b=OrderedCompletion('owner',source_only=True)
        b.observe(A,'a',Q,[12,31],[12345],1.)
        self.assertEqual(a.bank.digest(),b.bank.digest());self.assertEqual(a.map,b.map)
        self.assertEqual(a.cleanup(A,Q,None).row,b.cleanup(A,Q,None).row)
if __name__=='__main__':unittest.main()
