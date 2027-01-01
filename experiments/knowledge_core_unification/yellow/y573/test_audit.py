import copy,unittest,tempfile
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest
from experiments.knowledge_core_unification.yellow.y573.audit import verify_group,CAL,HELD
from experiments.knowledge_core_unification.yellow.y573.run import held_preflight
def fake():
 p=dict(tick=28,active=[0,1]);a=[2,3];s=dict(frame=dict(tick=29,active=a),previous={str(i):None for i in range(4)},columns={str(z):dict(learn=False) for z in a},edges=[dict(gain=1.) for _ in range(4)])
 g=dict(root=digest('root0'),rng=digest('rng0'),clock=[28,28],pre_route=dict(route=a,last_active=[28,28,26,27],gate=pack(np.ones(4,dtype=np.float32)),route_input=pack(np.zeros((1,64),dtype=np.float32))),stock=s,post_root=digest('root1'),post_rng=digest('rng1'),post_clock=[29,29])
 return g,p
class Tests(unittest.TestCase):
 def test_protocol_fixed(self):
  self.assertEqual(len(CAL),len(HELD));self.assertEqual(len(CAL),8);self.assertFalse(set(CAL)&set(HELD))
 def test_held_without_cal_seal_refuses(self):
  with tempfile.TemporaryDirectory() as d:
   held_preflight(Path(d),CAL[0])
   with self.assertRaises(AssertionError):held_preflight(Path(d),HELD[0])
 def test_valid(self):
  g,p=fake();self.assertTrue(verify_group(g,p))
 def test_stale_route_rejected(self):
  g,p=fake();g['pre_route']['last_active'][0]=27
  with self.assertRaises(ValueError):verify_group(g,p)
 def test_learning_or_attenuation_rejected(self):
  g,p=fake();g['stock']['edges'][0]['gain']=.5
  with self.assertRaises(ValueError):verify_group(g,p)
  g,p=fake();g['stock']['columns']['2']['learn']=True
  with self.assertRaises(ValueError):verify_group(g,p)
 def test_cross_root_and_duplicate_control_rejected(self):
  g,p=fake();prior=dict(post_root=digest('wrong'),post_rng=g['rng'],post_clock=g['clock'])
  with self.assertRaises(ValueError):verify_group(g,p,prior)
  g['candidate']={}
  with self.assertRaises(ValueError):verify_group(g,p)
if __name__=='__main__':unittest.main()
