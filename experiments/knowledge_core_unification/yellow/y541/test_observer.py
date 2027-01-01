"""Local actual USNeuronPool checks; not organism host ticks."""
import dataclasses,numpy as np,pytest,torch
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.local_rng import configure_noise_stream
from experiments.knowledge_core_unification.yellow.y387.local import clone_pool
from experiments.knowledge_core_unification.yellow.y434.calibration import predict
from experiments.knowledge_core_unification.yellow.y541.observer import observed_stock
from ziwago.organism.trainer_handoff import data_sha256

def eq_output(a,b):
 for f in dataclasses.fields(a):
  x,y=getattr(a,f.name),getattr(b,f.name)
  if isinstance(x,torch.Tensor):assert torch.equal(x,y),f.name
  else:assert data_sha256(x)==data_sha256(y),f.name

def eq_pool(a,b):
 assert set(vars(a))==set(vars(b))
 for k,v in vars(a).items():
  w=vars(b)[k]
  if isinstance(v,torch.Tensor):assert torch.equal(v,w),k
  elif k=='_noise_streams':
   assert set(v)==set(w)
   for j,g in v.items():assert torch.equal(g.get_state(),w[j].get_state())
  elif k=='cfg':assert v==w
  else:assert data_sha256(v)==data_sha256(w),k

@pytest.mark.parametrize('stochastic,metabolic',[(False,False),(True,False),(True,True)])
def test_exact_stock(stochastic,metabolic):
 torch.manual_seed(1249);p=USNeuronPool(128,USNeuronCfg(stochastic=stochastic));p.reset_state(1);configure_noise_stream(p,129,'test');p.enable_elif_metabolic_gate=metabolic
 p.v_s+=torch.linspace(-2,20,128);p.refr[0,::3]=2;p.energy[0,::5]=.45
 q=clone_pool(p)
 for i in range(8):
  a=torch.ones(1,128)*.2+torch.linspace(.8,0,128)*(i+1)/8.;z=torch.zeros_like(a);I=torch.full_like(a,1.5);args=(a,z,z,I);kw=dict(ach=.1,ne=.2)
  rng=torch.random.get_rng_state();expected=predict(p,args,kw);o=p.step(*args,**kw);post=torch.random.get_rng_state()
  torch.random.set_rng_state(rng);r,actual,reason=observed_stock(q,q.step,args,kw)
  assert reason is None and all(np.array_equal(x,y) for x,y in zip(actual,expected,strict=True))
  eq_output(o,r);eq_pool(p,q);assert torch.equal(torch.random.get_rng_state(),post)

def test_clip_guard_then_stock_exact():
 p=USNeuronPool(128,USNeuronCfg(stochastic=False));p.reset_state(1);p.v_d.fill_(1000.);q=clone_pool(p)
 a=torch.zeros(1,128);args=(a,a,a,torch.full_like(a,1.5))
 with pytest.raises(ValueError,match='Clipped or nonfinite'):predict(p,args,{})
 o=p.step(*args);r,d,why=observed_stock(q,q.step,args,{})
 assert d is None and 'Clipped or nonfinite' in why
 eq_output(o,r);eq_pool(p,q)
