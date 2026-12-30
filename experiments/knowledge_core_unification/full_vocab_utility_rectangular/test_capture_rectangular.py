import dataclasses,unittest
import numpy as np
import capture_contract as base
from test_capture_contract import make
from capture_rectangular import Probe,capture
from rectangular import choose
class Tests(unittest.TestCase):
 def test_no_fake_missing_stop_capture(self):
  W,tokens,sources=make();h=base.handoff.data_sha256(W);p=[]
  for i,s in enumerate(sources):p.append(Probe(s.source,s.context if i<6 else 2,s.current_source_receipt_sha,s.onset.pair_id,s.onset.target_token_id,s.onset.feature_bytes,s.onset.feature_sha,i>=6))
  candidates=sources[:6];x,r=capture(W,h,tokens,tuple(p),candidates,column_chunk=7);self.assertEqual(x.errors.shape[0],6);self.assertEqual(x.baseline.shape[0],8);self.assertEqual(r['missing_STOP_error_arrays'],0);self.assertEqual(len(r['missing_STOP_probes']),2);self.assertFalse(r['execution_permitted']);a=choose(x,prior=(0,1),quota=2,dose=4,top_k=4);b=choose(x,prior=(0,1),quota=2,dose=4,method='dense');self.assertEqual(a['chosen'],b['chosen']);self.assertEqual(a['receipts'],b['receipts']);self.assertEqual(len(a['after']),8)
  with self.assertRaises(ValueError):capture(W,h,tokens,tuple(p),sources)
 def test_source_onset_mismatch_refused(self):
  W,tokens,sources=make();h=base.handoff.data_sha256(W);p=tuple(Probe(s.source,s.context,s.current_source_receipt_sha,s.onset.pair_id,s.onset.target_token_id,s.onset.feature_bytes,s.onset.feature_sha,False)for s in sources);bad=(dataclasses.replace(p[0],actual_ONSET_pair_id='other'),)+p[1:]
  with self.assertRaises(ValueError):capture(W,h,tokens,bad,sources)
if __name__=='__main__':unittest.main()
