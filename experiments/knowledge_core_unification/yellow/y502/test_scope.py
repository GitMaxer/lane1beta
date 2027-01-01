import torch
from types import SimpleNamespace
from experiments.knowledge_core_unification.yellow.y502.run import LAPLACE,CONCEPT,HIPPO,MODES,target_paths,concept_pin,laplace_pin,put

def test_scope():
 assert target_paths('stock')==() and target_paths('laplace')==LAPLACE and target_paths('concept')==CONCEPT
 assert all(target_paths(m)==HIPPO for m in MODES[3:])
 assert not any(p[-1] in ('_language_recall','_prev_ca3_act','last_winner_concept_idx') for p in HIPPO)
 b=SimpleNamespace(state=torch.ones(2,1,2),alphas=torch.ones(2,1,1)*.5,taus=torch.ones(2),dt=1.,feature_dim=2,num_scales=2,tau_min=1.,tau_max=2.)
 e=SimpleNamespace(narrative_concept_trace=torch.tensor([.1,.2]),last_concept_vec=torch.tensor([.1,.2]),w_semantic_graph=torch.eye(2))
 c=SimpleNamespace(life=SimpleNamespace(hippo=SimpleNamespace(laplace=b,episodic=e)));a=laplace_pin(c);z=concept_pin(c)
 old=b.state;put(c,LAPLACE[0],torch.zeros_like(old));assert laplace_pin(c)[0]==a[0] and laplace_pin(c)[1]!=a[1] and torch.equal(old,torch.ones_like(old))
 assert concept_pin(c)==z
