import torch
from types import SimpleNamespace
from experiments.knowledge_core_unification.yellow.y496.run import RATIO,FATIGUE,BIO,MODES,target_paths,coupled,put

def test_scope_coupled():
 assert tuple(p[-1] for p in RATIO)==('num_state','den_state','max_log_state')
 assert target_paths('ratio')==RATIO and target_paths('fatigue_context')==FATIGUE
 assert all(target_paths(m)==BIO for m in ('bio','all_narrow_bio','current_placebo'))
 assert not any('lag_plv' in '.'.join(p) for p in BIO)
 old=torch.tensor([1.,2.]);b=SimpleNamespace(num_state=old,den_state=torch.tensor([1.,1.]),max_log_state=torch.tensor([0.,0.]));c=SimpleNamespace(moe_cortex=SimpleNamespace(bio_rwkv=b));pin=coupled(c)
 put(c,RATIO[0],torch.tensor([2.,3.]));assert coupled(c)!=pin and torch.equal(old,torch.tensor([1.,2.]))
 put(c,RATIO[0],old);assert coupled(c)==pin

def test_refuses_invalid_denominator():
 import pytest
 b=SimpleNamespace(num_state=torch.tensor([1.]),den_state=torch.tensor([0.]),max_log_state=torch.tensor([0.]))
 c=SimpleNamespace(moe_cortex=SimpleNamespace(bio_rwkv=b))
 with pytest.raises(ValueError):coupled(c)
