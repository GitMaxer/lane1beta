import unittest
from types import SimpleNamespace
import torch
from actual_transition_shadow import ActualTransitionBase
from native_flat_scope import t_sha
from transition_base_scores import compact
class TransitionShadow(unittest.TestCase):
 def test_bounded_changes_and_exact_score_guard(self):
    g=torch.Generator().manual_seed(18001);w=torch.zeros((516,50257),dtype=torch.float32);w[128:384]=torch.randn(256,50257,generator=g)*.01;ids=list(range(50257));loop=SimpleNamespace(w_projector=w,token_ids=ids,token_to_col={t:i for i,t in enumerate(ids)});core=SimpleNamespace(spiking_language_loop=loop);a=ActualTransitionBase(core)
    f=torch.randn(516,generator=g);w[0,0]=.1;w[128,17]=.2;w[515,50256]=-0.
    z=dict(source=dict(rows=[dict(position=0,eventful=True,feature=f.tolist(),feature_sha=t_sha(f),scores_sha=t_sha(f@w))]))
    r=a.audit(z);self.assertEqual(r['status'],'complete');self.assertEqual(r['changed_columns'],3);self.assertTrue(r['rows'][0]['exact'])
    w[0,:4097]=1.;self.assertEqual(a.audit(z)['status'],'refused_capacity')
    a.base[0,0]+=1
    with self.assertRaises((ValueError,RuntimeError)):a.audit(z)
 def test_positive_zero_outside_guard(self):
    w=torch.zeros((516,50257));w[0,0]=-0.
    with self.assertRaises((ValueError,RuntimeError)):compact(w)
