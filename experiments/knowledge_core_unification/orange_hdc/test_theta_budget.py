import copy,unittest
from theta_budget import capture,forecast,minimal_neutral
from ziwago.memory.dual_hippocampus import ThetaClock
class ClockBudget(unittest.TestCase):
    def test_exact_native_oracle_profiles(self):
        for mode,cycle in [('token',2),('token',4),('token',8),('token',16),('baseline',8),('fast',8)]:
            for start in range(24):
                for prior_spend in(False,True):
                    c=ThetaClock(mode=mode,cycle_steps=cycle)
                    for _ in range(start):
                        c.step(token_event=True)
                        if prior_spend and c.retrieval_allowed():c.mark_retrieved()
                    root=capture(c)
                    for schedule in ((False,)*16,(True,)*16,tuple(i%3==0 for i in range(32))):
                        for spend in(False,True):
                            ref=copy.deepcopy(c);out=forecast(c,schedule,spend)
                            for ev,(_,a,z)in zip(schedule,out):
                                ref.step(token_event=ev);self.assertEqual(a,ref.retrieval_allowed())
                                if a and spend:ref.mark_retrieved()
                                self.assertEqual(z,capture(ref))
                    self.assertEqual(capture(c),root)
                    ref=copy.deepcopy(c);expected=None
                    for i in range(33):
                        q=copy.deepcopy(ref);q.step(token_event=True)
                        if q.retrieval_allowed():expected=i;break
                        ref.step(token_event=True)
                        if ref.retrieval_allowed():ref.mark_retrieved()
                    self.assertEqual(minimal_neutral(c,32),expected)
        with self.assertRaises((ValueError,RuntimeError)):forecast(ThetaClock(),(1,),True)
