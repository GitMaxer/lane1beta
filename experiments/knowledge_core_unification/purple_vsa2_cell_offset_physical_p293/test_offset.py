"""Run only against the isolated patched P293 package, not active runtime."""
import torch,pytest,inspect
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
pytestmark=pytest.mark.skipif("experimental_local_vth_offset" not in inspect.signature(USNeuronPool.step).parameters,reason="isolated P293 candidate only")

def make():
 p=USNeuronPool(4,USNeuronCfg(stochastic=False));p.reset_state(1);return p

def state(p):return {k:v.clone() for k,v in vars(p).items() if isinstance(v,torch.Tensor)}

def same(a,b):return set(a)==set(b) and all(torch.equal(a[k],b[k])for k in a)

def test_zero_and_admission():
 a,b=make(),make();g=torch.ones(1,4);z=torch.zeros_like(g);oa=a.step(g,z,z);ob=b.step(g,z,z,experimental_local_vth_offset=z);assert torch.equal(oa.theta_eff,ob.theta_eff) and torch.equal(oa.s,ob.s) and same(state(a),state(b))
 p=make();prior=state(p)
 for bad in (torch.ones(1,4)*.26,torch.ones(4),torch.tensor([[float('nan'),0.,0.,0.]]),torch.ones(1,4,dtype=torch.float64)):
  with pytest.raises(ValueError):p.step(g,z,z,experimental_local_vth_offset=bad)
  assert same(prior,state(p))

def test_actual_threshold_offset():
 a,b=make(),make();g=torch.ones(1,4);z=torch.zeros_like(g);offset=torch.tensor([[.194,.036,0.,0.]]);oa=a.step(g,z,z);ob=b.step(g,z,z,experimental_local_vth_offset=offset);assert torch.allclose(oa.theta_eff-ob.theta_eff,offset,atol=4e-6,rtol=0);assert torch.equal(oa.v_d,ob.v_d) and torch.equal(oa.v_a,ob.v_a)
