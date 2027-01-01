import unittest,copy
import numpy as np
from history_schedule import sequence,SCHEDULES
from forecast_fit import fit,scores,selectors,top
from permutation_atlas import classify
class FollowupTests(unittest.TestCase):
 def test_equal_history_input_counts(self):
    for n in (1,32,96):
      for m in SCHEDULES:
        x=sequence(n,m);self.assertEqual(len(x),2*n);self.assertEqual(sum(x),n);self.assertEqual([i for i in range(sum(x))],list(range(n)))
 def test_forecast_does_not_read_held_target(self):
    r=np.random.default_rng(42);rows=[dict(phase=i,features=r.normal(size=28).tolist(),reachable=i%3,opponent_possible=i%5==0) for i in range(32)];model=dict(model=fit(rows[:16],1.),time_model=fit(rows[:16],1.,True));h=dict(seed=100,rows=rows[16:]);before=selectors(model,h);after=copy.deepcopy(h)
    for x in after['rows']:x['reachable']=10000-x['reachable'];x['opponent_possible']=not x['opponent_possible']
    self.assertEqual(before['forecast'],selectors(model,after)['forecast']);self.assertEqual(before['past'],selectors(model,after)['past']);self.assertEqual(before['time'],selectors(model,after)['time'])
 def test_atlas_probe_abstains_zero(self):
    x=np.zeros((6,32));r=classify([x],[x],1);self.assertEqual(r,dict(correct=0,covered=0,assigned=6))
if __name__=='__main__':unittest.main()
