import unittest
from ziwago.scco.causal_memory import ContextMemory,Profile
from ziwago.scco.action_genesis import ActionOutcome

class ContextMemoryTest(unittest.TestCase):
    def initial(self):return Profile.fit([(x,a,int(x==a)) for x in range(2) for a in range(2) for _ in range(20)])
    def run_ep(self,m,i,x,reverse):
        a=m.decide(i,2*i,x);m.resolve(ActionOutcome(i,2*i+1,a,int(a==(x^reverse))))
    def test_receipt_mismatch_atomic(self):
        m=ContextMemory(self.initial(),1);a=m.decide(0,0,0)
        with self.assertRaises(ValueError):m.resolve(ActionOutcome(0,1,1-a,1))
        self.assertIsNotNone(m.pending);m.resolve(ActionOutcome(0,1,a,1))
        with self.assertRaises(ValueError):m.resolve(ActionOutcome(0,1,a,1))
    def test_monotonic_and_pending(self):
        m=ContextMemory(self.initial(),1);m.decide(0,0,0)
        with self.assertRaises(ValueError):m.decide(1,2,1)
        m.resolve(ActionOutcome(0,1,0,1))
        with self.assertRaises(ValueError):m.decide(1,1,1)
    def test_reuse(self):
        p=self.initial();m=ContextMemory(p,1)
        for i in range(100):self.run_ep(m,i,i%2,int(20<=i<60))
        self.assertEqual(len(m.profiles),2);self.assertIs(m.profiles[0],p);self.assertEqual(m.active,0)
        self.assertTrue(any(e['event']=='reuse' for e in m.events))
    def test_budget(self):
        m=ContextMemory(self.initial(),1,budget=5)
        for i in range(100):self.run_ep(m,i,i%2,1)
        self.assertEqual(m.spent,5);self.assertFalse(m.probing)
    def test_reset(self):
        m=ContextMemory(self.initial(),1,capacity=1)
        for i in range(100):self.run_ep(m,i,i%2,int(20<=i<60))
        self.assertEqual(len(m.profiles),1);self.assertGreaterEqual(sum(e['event']=='acquire' for e in m.events),2)
    def test_no_self_confirmation(self):
        m=ContextMemory(self.initial(),1);m.decide(0,0,0)
        with self.assertRaises(ValueError):m.resolve({'reward':1})
        self.assertEqual(m.spent,0);self.assertEqual(m.last_ep,-1)

class StrictQualificationTest(unittest.TestCase):
    def test_exact_null(self):
        from ziwago.scco.causal_memory import action_null_p
        strong=[(x,a,int(a==x)) for x in range(2) for a in range(2) for _ in range(6)]
        null=[(x,a,r) for x in range(2) for a in range(2) for r in (0,1)*3]
        self.assertLess(action_null_p(strong),.01);self.assertEqual(action_null_p(null),1.)
    def test_guard_defer(self):
        p=Profile.fit([(x,a,int(x==a)) for x in range(2) for a in range(2) for _ in range(20)])
        m=ContextMemory(p,3,alpha=.05,probe_min=24,probe_max=24);m.probing=True
        # Balanced non-predictive outcomes within each cell.
        seen={}
        for i in range(24):
            x=i%2;a=m.decide(i,2*i,x);k=(x,a);r=seen.get(k,0)%2;seen[k]=seen.get(k,0)+1;m.resolve(ActionOutcome(i,2*i+1,a,r))
        self.assertEqual(len(m.profiles),1);self.assertEqual(m.events[-1]['event'],'defer')
