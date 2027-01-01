import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from observe_pre import observe_pre
from physical_prediction import predict
from factorized_prediction import Kernel
from phase_scan import _actual_tick,_checkpoint
class FactorizedTests(unittest.TestCase):
 def test_actual_native_and_batched_exact(self):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        q=expanded_owner(18461,Path(root));src=ExpandedSource(q,18461);before=_checkpoint(q)
        try:
          with q.evaluation_context(strict_content=True):
            for i in range(12):
                with observe_pre(q) as (d,p):r=_actual_tick(q,src,FIT[i%8],'stock')
                for key,pre in p.items():
                    row=d[key];g=torch.tensor(row['g_tree']);k=Kernel(pre);m,j=k.evaluate(g,derivative=True);ref,der=predict(pre,g)
                    self.assertTrue(torch.equal(m,ref));self.assertTrue(torch.equal(j,der));counts,mm=k.counts(g);np.testing.assert_array_equal(mm.numpy(),row['margin']);self.assertEqual(int(counts[0]),int(np.count_nonzero(row['emitted'])))
                    props=torch.stack([(g[0]+x).clamp(0,8) for x in (-.3,-.05,0,.03,.35)])
                    batch,_=k.counts(props)
                    expected=torch.cat([predict(pre,x[None,:])[0] for x in props],0);actual,_=k.evaluate(props,derivative=True)
                    self.assertTrue(torch.equal(expected,actual))
          self.assertEqual(_checkpoint(q),before)
        finally:q.close()
if __name__=='__main__':unittest.main()
