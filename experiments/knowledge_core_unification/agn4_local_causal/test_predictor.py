import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from observe_pre import observe_pre
from physical_prediction import predict
from phase_scan import _actual_tick,_checkpoint
class PredictorTests(unittest.TestCase):
 def test_actual_native_and_derivative(self):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        q=expanded_owner(18331,Path(root));src=ExpandedSource(q,18331);before=_checkpoint(q)
        try:
          with q.evaluation_context(strict_content=True):
            for i in range(8):
                with observe_pre(q) as (d,p):r=_actual_tick(q,src,FIT[i],'stock')
                for key,pre in p.items():
                    row=d[key];g=torch.tensor(row['g_tree']);m,j=predict(pre,g)
                    np.testing.assert_allclose(m.numpy(),row['margin'],rtol=0,atol=2e-5)
                    h=.01;mp,_=predict(pre,g+h);mm,_=predict(pre,g-h);fd=(mp-mm)/(2*h)
                    np.testing.assert_allclose(fd.numpy(),j.numpy(),rtol=.02,atol=.002)
          self.assertEqual(_checkpoint(q),before)
        finally:q.close()
if __name__=='__main__':unittest.main()
