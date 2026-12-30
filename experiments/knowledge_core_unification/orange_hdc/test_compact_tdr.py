import os,unittest
from pathlib import Path
import torch
from compact_tdr import TDRWindow,CompactRows,compact_rank,CompactPostings
from ziwago.core.sdr import CompositionalVSABPEEncoder
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class TDR(unittest.TestCase):
 def test_actual_proposal_and_stale(self):
  a=Path(os.environ['ORANGE_BPE_ASSETS']);e=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=19);ids=(0,12,40,198,257,1883,2048,5000,50256);w=TDRWindow(e,ids);q=e.project_token_to_cortex(1883);queries=((q,[12,1883],{'budget':3,'target_token':5000,'pool_c_scores':{40:.7},'reserved_tokens':[0]}),)
  try:
   got,_,_=w.query(e,queries);want=w.reference.propose(q,[12,1883],ids,**queries[0][2]);self.assertEqual(got[0],want)
   e.w_proj[0,0]+=1
   with self.assertRaises(ValueError):w.query(e,queries)
  finally:w.close()
 def test_tie(self):
  p=CompactPostings([[0,2],[1,2],[]],3);self.assertEqual(compact_rank(p,[0,1],3,2),[2,0])
