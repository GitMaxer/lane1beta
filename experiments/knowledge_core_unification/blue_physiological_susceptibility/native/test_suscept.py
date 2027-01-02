import unittest,torch,numpy as np,math
from suscept_gate import redistribute,choose_pairs
from comparator_observer import trace_step
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from causal_schedule import array
class TestSuscept(unittest.TestCase):
 def test_exact_common(self):
  x=torch.linspace(.1,7.8,128).reshape(1,-1);h=np.random.default_rng(42).random((4,128));p=(-np.linspace(.01,10.,128),np.zeros(128),np.zeros(128,dtype=bool),np.ones(128,dtype=bool))
  gs,amt=choose_pairs(x,h,4,p);self.assertGreater(len(gs),0)
  for k,m in enumerate(('static','temporal','permuted','susceptibility')):
   y,prop,app,ps=redistribute(x,h,4,m,p);self.assertEqual(app,math.fsum(amt));self.assertEqual(math.fsum(x[0].tolist()),math.fsum(y[0].tolist()));self.assertEqual(int((y!=x).sum()),2*len(gs))
 def test_eligibility(self):
  x=torch.ones(1,32);h=np.random.default_rng(1).random((4,32));p=(-np.ones(32),np.ones(32),np.zeros(32,dtype=bool),np.ones(32,dtype=bool));self.assertIs(redistribute(x,h,4,'susceptibility',p)[0],x)
 def test_actual_trace(self):
  p=USNeuronPool(8,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));p.reset_state(1);z=torch.zeros(1,8)
  out,r=trace_step(p.step,z,z,z,i_ext=z)
  self.assertEqual(int(array(r['supra']).sum()),out.refractory_dwell_summary['supra_count']);self.assertEqual(array(r['margin']).shape,(1,8))
if __name__=='__main__':unittest.main()
