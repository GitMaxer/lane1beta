import unittest,numpy as np
from pair_local import observed,local_endpoint,acquire_local
from consolidation import Memory
from receptor import DIM

def rec(m,s):
 f=np.zeros(DIM);f[1]=1.
 return dict(margin=np.array(m,float),spikes=np.asarray(s),open=np.ones(len(m),bool),slope=np.ones(len(m)),sd=np.full(len(m),.1),feature=f,radius=1.,angle=.2,chemistry=.5,basis=np.empty((len(m),0)))
class Contracts(unittest.TestCase):
 def test_no_fabricated_events(self):
  a=rec([-.01,.03],[1,1]);b=rec([-.02,.02],[0,1]);t,_,r=observed(a,b);self.assertEqual(t.sum(),0.);self.assertEqual(r['observed'],1)
 def test_actual_sign_and_gate(self):
  a=rec([.01,-.02],[1,0]);b=rec([-.02,.03],[0,1]);t,_,r=observed(a,b);np.testing.assert_equal(t,[1,-1]);a['open'][0]=False;np.testing.assert_equal(observed(a,b)[0],[0,-1])
 def test_peer_gradient_and_abstention(self):
  a=rec([.01,-.03],[1,0]);b=rec([-.01,.03],[0,1]);c=rec([-.03,-.01],[0,0]);d=rec([-.04,-.02],[0,0]);c['feature'][1]=0.;c['feature'][2]=1.;d['feature']=c['feature'].copy()
  pairs=[dict(phase=1,zones={0:(a,b)}),dict(phase=1,zones={0:(c,d)})]
  ms=[Memory.empty(2)];v,r=acquire_local(pairs,ms);self.assertGreater(v[0].norm,0);self.assertGreater(r[0]['peer_only'],0)
  v,r=acquire_local([dict(phase=1,zones={0:(a,b)}),dict(phase=1,zones={0:(b,a)})],ms);self.assertEqual(v[0].norm,0.)
 def test_provenance(self):
  with self.assertRaises(ValueError):acquire_local([dict(phase=1,zones={})],[Memory.empty(2)])
if __name__=='__main__':unittest.main()
