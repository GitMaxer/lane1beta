import torch
import pytest
from experiments.knowledge_core_unification.purple_vsa2_source_clock_receiver_p222.load import patched_module

def test_clock_and_silent_credit():
    m=patched_module();rng=torch.Generator().manual_seed(7);E=torch.randn(128,256,generator=rng)*.05;T=torch.randn(256,128,generator=rng)*.05;ff=torch.randn(2,2,64,generator=rng);x=torch.zeros(2,128);src=torch.full((2,128),-2,dtype=torch.long);src[1,3]=1;g=torch.randn(128,generator=rng)
    assert all(not a.any() for a in m._source_clock_population(x,src,ff,(10,11),E,T,g));assert not m._source_clock_population(x,src,ff,(10,11),E,T).any();x[1,3]=1
    assert not torch.equal(m._source_clock_population(x,src,ff,(10,11),E,T),m._source_clock_population(x,src,ff,(10,14),E,T))
    with pytest.raises(ValueError):m._source_clock_population(x,src,ff,(10,10),E,T,g)
