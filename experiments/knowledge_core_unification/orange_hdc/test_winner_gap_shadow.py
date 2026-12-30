import torch,unittest
from native_flat_scope import t_sha
from source_alignment_fork import select_score,winner_gap_shadow
class WinnerGap(unittest.TestCase):
 def test_near_tie_vs_offset(self):
    W=torch.eye(3);g={'train':('old','context')}
    def row(f):
      x=torch.tensor(f,dtype=torch.float32);return dict(feature=f,feature_sha=t_sha(x),scores_sha=t_sha(x@W),eventful=True,qualified=True)
    ref={'train':row([1.,.99,0.])};cand={0:{'train':row([.99,1.,0.])},1:{'train':row([2.,1.99,1.])},2:{'train':row([.99,.99,0.])},3:{'train':row([.7,.8,0.])}}
    # Dose2 tie beats dose0 L2 but not strict winner gap.
    choice,_=select_score(ref,cand,g,W);self.assertEqual(choice[g['train']],2)
    s=winner_gap_shadow(ref,cand,g,W,choice,eos_col=2)[0]
    self.assertEqual(s['shadow_lowest_strict_dose'],1);self.assertTrue(s['disagreement'])
    self.assertTrue(s['candidates'][2]['entries'][0]['candidate_tie']);self.assertTrue(s['candidates'][2]['entries'][0]['exact_winner_retained']);self.assertFalse(s['candidates'][2]['entries'][0]['strict_retained'])
