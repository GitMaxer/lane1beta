import numpy as np
import pytest
from hashlib import sha256
from experiments.knowledge_core_unification.orange_morphogenesis.ordered_harmonic_binding import encode
from .lazy_phase_source import CanonicalPhaseSource
from .source_relation_atlas import PhaseSource,Fact,SourceRelationAtlas
from .nested_role_binding import NestedBinding

def test_exact_lazy_and_dense_source():
    rng=np.random.default_rng(42);bins=np.array([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(32)])
    g=sha256(b"generation").hexdigest();src=CanonicalPhaseSource(bins,g,512)
    H=encode(bins,32).reshape(len(bins),8,8,8).transpose(0,2,1,3).reshape(len(bins),512)
    Z=H[:,::2]+1j*H[:,1::2];Z/=abs(Z)
    assert np.array_equal(src.rows(np.arange(len(bins))),Z)
    assert np.array_equal(src.rows(3),Z[3])
    small=CanonicalPhaseSource(bins,g,64);assert np.array_equal(small.rows([0,5]),Z[[0,5],:32])
    b=NestedBinding.seeded(44,8);a=SourceRelationAtlas(src,b,8,block_size=4,batched=True);d=SourceRelationAtlas(PhaseSource(Z,g),b,8,block_size=4,batched=True)
    l=a.lease;k=d.lease
    for i in range(8):
        f=Fact(str(i),"source",sha256(str(i).encode()).hexdigest(),(i,i+1,i+2));l,_=a.revise(l,i,f);k,_=d.revise(k,i,f)
        assert np.array_equal(a.geometry(l),d.geometry(k))
    assert np.array_equal(a.request(l,{0:2,1:3},2)[0],d.request(k,{0:2,1:3},2)[0])
    with pytest.raises(ValueError):src.rows([-1])
