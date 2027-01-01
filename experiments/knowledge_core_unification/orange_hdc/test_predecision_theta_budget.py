import copy,unittest
from predecision_theta_budget import plan
from theta_budget import capture,minimal_neutral
from ziwago.memory.dual_hippocampus import ThetaClock
class PrepBudget(unittest.TestCase):
 def test_native_oracle(self):
    for mode,k in [('token',2),('token',4),('token',8),('token',16),('baseline',8),('fast',8)]:
     for start in range(24):
      for spend in(False,True):
       c=ThetaClock(mode=mode,cycle_steps=k)
       for _ in range(start):
        c.step(token_event=True)
        if spend and c.retrieval_allowed():c.mark_retrieved()
       root=capture(c)
       for prep in ((True,),(True,True),(True,)*3,(True,)*4,(True,False,False,True)):
        w=copy.deepcopy(c);want=None
        for n in range(33):
         q=copy.deepcopy(w)
         for j,e in enumerate(prep):
          q.step(token_event=e)
          if q.retrieval_allowed():want=dict(warmup_events=n,first_prep_event=j);break
         if want is not None:break
         w.step(token_event=True)
         if w.retrieval_allowed():w.mark_retrieved()
        self.assertEqual(plan(c,prep,32),want)
       self.assertEqual(capture(c),root)
    c=ThetaClock(mode='token',cycle_steps=8)
    for _ in range(96):
     c.step(token_event=True)
     if c.retrieval_allowed():c.mark_retrieved()
    self.assertEqual(minimal_neutral(c,8),4);self.assertEqual(plan(c,(True,True),8),dict(warmup_events=3,first_prep_event=1))
