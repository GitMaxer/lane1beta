import unittest
from .trace import Policy,Trace
class TestTrace(unittest.TestCase):
    def trigger(self,t,tick=1,*,winner=True,awake=True,prior=True,nov=.20):
        self.assertEqual(t.before(tick,awake=awake,has_input=True,has_prior=prior,mode='latched'),(1.,None,False))
        t.after(tick,awake=awake,has_input=True,has_prior=prior,novelty=nov,actual_winner=winner)
    def silent(self,t,tick,mode='latched',awake=True,prior=True):
        a=t.before(tick,awake=awake,has_input=False,has_prior=prior,mode=mode)
        t.after(tick,awake=awake,has_input=False,has_prior=prior,novelty=0.,actual_winner=False)
        return a
    def test_delayed_causal_decay_and_expiration(self):
        t=Trace(Policy());self.trigger(t)
        a,b=self.silent(t,2),self.silent(t,3)
        self.assertEqual(a[1:],(1,True));self.assertEqual(b[1:],(1,True));self.assertLess(a[0],b[0]);self.assertEqual(self.silent(t,4),(1.,None,False))
    def test_unqualified_event_never_latches(self):
        for kw in ({'winner':False},{'prior':False},{'awake':False},{'nov':0.}):
            t=Trace(Policy());self.trigger(t,**kw);self.assertEqual(self.silent(t,2),(1.,None,False))
    def test_sleep_or_empty_prior_clears(self):
        for kw in ({'awake':False},{'prior':False}):
            t=Trace(Policy());self.trigger(t);self.assertEqual(self.silent(t,2,**kw),(1.,None,False));self.assertEqual(self.silent(t,3),(1.,None,False))
    def test_new_unqualified_input_replaces_old_latch(self):
        t=Trace(Policy());self.trigger(t);self.trigger(t,2,winner=False);self.assertEqual(self.silent(t,3),(1.,None,False))
    def test_matched_fixed_same_receipt_gate(self):
        t=Trace(Policy(fixed=.9));self.trigger(t);self.assertEqual(self.silent(t,2,'fixed'),(.9,1,True))
    def test_reject_gap_and_policy(self):
        t=Trace(Policy());self.trigger(t)
        with self.assertRaises(ValueError):self.silent(t,3)
        with self.assertRaises(ValueError):Policy(drop=.9)
    def test_receipt_pairing_and_no_replay(self):
        t=Trace(Policy());t.before(1,awake=True,has_input=False,has_prior=True,mode='latched')
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            t.after(1,awake=True,has_input=True,has_prior=True,novelty=.2,actual_winner=True)
        with self.assertRaisesRegex(ValueError,'missing terminal'):
            t.before(2,awake=True,has_input=False,has_prior=True,mode='latched')
        t.after(1,awake=True,has_input=False,has_prior=True,novelty=0.,actual_winner=False)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            t.after(1,awake=True,has_input=True,has_prior=True,novelty=.2,actual_winner=True)
        self.assertEqual(self.silent(t,2),(1.,None,False))
    def test_strict_initial_and_observation_types(self):
        with self.assertRaises(TypeError):Trace(Policy(),credit=1.)
        with self.assertRaises(ValueError):Policy(scale=True)
        with self.assertRaises(ValueError):Trace(Policy()).before(True,awake=True,has_input=False,has_prior=True,mode='latched')
        with self.assertRaises(ValueError):Trace(Policy()).before(1,awake=1,has_input=False,has_prior=True,mode='latched')
if __name__=='__main__':unittest.main()
