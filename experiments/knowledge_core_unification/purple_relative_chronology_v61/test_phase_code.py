import dataclasses,unittest
import numpy as np
from test_relative_path import record
from phase_code import bundle,distance,phase_key
def inputs(path):
    a=np.zeros(64);a[0]=1;a[3]=.1;b=np.zeros(64);b[1]=1;b[3]=.1
    return [a if v=='A'else b if v=='B'else np.zeros(64)for v in path]+[np.roll(a,1)]
def run(path,t=10):return bundle(record(path,t),inputs(path),t)
class PhaseCode(unittest.TestCase):
 def test_absolute_equivariance_relative_invariance(self):
    a,b=run('A0B',0),run('A0B',257)
    for k in ('bag','event_rank','source_relative_clock','prep_relative_clock'):self.assertTrue(np.array_equal(a[k],b[k]))
    self.assertTrue(np.allclose(b['prep_absolute_clock'],a['prep_absolute_clock']*np.exp(1j*257*phase_key(64)),rtol=0,atol=1e-12))
 def test_same_gap_anchor_collapses_relative_motor_timing(self):
    a,b,c=run('0AB'),run('A0B'),run('AB0')
    self.assertTrue(np.array_equal(a['source_relative_clock'],c['source_relative_clock']))
    self.assertFalse(np.array_equal(a['source_relative_clock'],b['source_relative_clock']))
    self.assertTrue(all(np.array_equal(a['event_rank'],x['event_rank'])for x in (b,c)))
    self.assertNotEqual(a['motor_lag_from_first_source'],c['motor_lag_from_first_source'])
    self.assertGreater(distance(a['prep_relative_clock'],c['prep_relative_clock']),.01)
 def test_bag_same_repetition_order_distinct(self):
    a,b=run('AAB'),run('ABA')
    self.assertTrue(np.allclose(a['bag'],b['bag'],atol=1e-15,rtol=0))
    self.assertGreater(distance(a['event_rank'],b['event_rank']),.01)
if __name__=='__main__':unittest.main()
