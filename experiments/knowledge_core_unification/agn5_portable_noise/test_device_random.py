import unittest,tempfile
from pathlib import Path
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint
from device_random_control import scoped,run
from portable_background import uniform,sample
class DeviceRandomTests(unittest.TestCase):
 def test_scope_restoration(self):
    torch.set_num_threads(1);b=torch.bernoulli;t=torch.Tensor.topk
    with tempfile.TemporaryDirectory() as root:
      q=scaled_owner(19129,Path(root),columns=2,neurons=32,stochastic=False);src=ExpandedSource(q,19129);before=_checkpoint(q)
      try:
       with q.evaluation_context(strict_content=True):
        with scoped(q,19129,'both') as r:
          a=_actual_tick(q,src,FIT[0],'stock')
          for z in a['active_experts']:
            self.assertIn('background_sha',r[(a['tick'],z)]);self.assertIn('pv_sha',r[(a['tick'],z)])
        self.assertIs(torch.bernoulli,b);self.assertIs(torch.Tensor.topk,t)
       self.assertEqual(_checkpoint(q),before)
      finally:q.close()
 def test_repeat_semantic_background(self):
    with tempfile.TemporaryDirectory() as root:
      p=Path(root);(p/'a').mkdir();(p/'b').mkdir();a=run(19131,p/'a',2,32,'cpu','both',4);b=run(19131,p/'b',2,32,'cpu','both',4)
      for x,y in zip(a['rows'],b['rows'],strict=True):
        self.assertEqual(x['background_and_pv'],y['background_and_pv']);self.assertEqual(x['spike_sha'],y['spike_sha']);self.assertEqual(x['cue_sha'],y['cue_sha'])
 def test_portable_counter_stream(self):
    a=uniform((65536,),19131,2,5);b=uniform((65536,),19131,2,5);c=uniform((65536,),19131,2,6);self.assertTrue(torch.equal(a,b));self.assertFalse(torch.equal(a,c));self.assertAlmostEqual(float(a.mean()),.5,delta=.01);self.assertTrue(bool((a>=0).all() and (a<1).all()));p=torch.full((65536,),.012);v=sample(p,19131,2,5);self.assertLess(abs(float(v.mean())-.012),.003)
if __name__=='__main__':unittest.main()
