import json,tempfile,unittest
from pathlib import Path
import torch,numpy as np
from agn2_native.actual_agn2 import owner,flatten,compare,Source,_actual_tick,_checkpoint,BranchAdapter,CONTACT_BUDGET,DOSE_FRACTION
from agn2_native.phys_trace import observe_actual

class TestActual(unittest.TestCase):
 def test_native_scope_and_dose(self):
  torch.set_num_threads(1)
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
   q=owner(17903,root,1.);before=_checkpoint(q);src=Source(q,17903,None);d={}
   try:
    for mode in ('stock','disabled','flat','typed'):
     a=None if mode=='stock' else BranchAdapter(q,mode=mode,seed=19903,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
     with q.evaluation_context(strict_content=True):
      with observe_actual(q) as trace:r=[_actual_tick(q,src,(0,5,7),mode,a,learn=False)]
     self.assertEqual(_checkpoint(q),before);d[mode]=dict(rows=r,diag=flatten(trace,r))
    p=compare(d['stock'],d['disabled']);self.assertEqual(p['counts']['whole_spike_changed'],0);self.assertEqual(max(p['maximum'].values()),0.)
    c=compare(d['typed'],d['flat']);self.assertGreater(c['counts']['positive_matched'],0);self.assertEqual(c['counts']['positive_matched'],c['counts']['common_slots'])
    self.assertTrue(all(x['raw_branch'].shape==(1,7) for x in d['typed']['diag'].values()))
   finally:q.close()
 def test_actual_latch_predicate(self):
  x=np.array([True,True,False]);r=np.array([0.,1.,0.]);down=np.array([False,False,True]);self.assertEqual((x&(r<=0)&~down).tolist(),[True,False,False])
if __name__=='__main__':unittest.main()
