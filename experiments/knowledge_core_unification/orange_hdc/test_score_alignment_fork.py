import torch,unittest
from native_flat_scope import t_sha
from source_alignment_fork import select,select_score
class ScoreGeometry(unittest.TestCase):
 def test_readout_relevant_geometry_and_exact_hash(self):
    W=torch.tensor([[1.,0.],[0.,0.]])
    def row(f):
      x=torch.tensor(f,dtype=torch.float32);return dict(feature=f,feature_sha=t_sha(x),scores_sha=t_sha(x@W),eventful=True,qualified=True)
    ref={'train':row([1.,0.])};groups={'train':('old','context')};cand={0:{'train':row([.9,0.])},1:{'train':row([1.,3.])},2:{'train':row([.8,0.])},3:{'train':row([.7,0.])}}
    self.assertEqual(select(ref,cand,groups)[0][('old','context')],0)
    self.assertEqual(select_score(ref,cand,groups,W)[0][('old','context')],1)
    cand[2]['train']['scores_sha']='0'*64
    with self.assertRaises((ValueError,RuntimeError)):select_score(ref,cand,groups,W)
