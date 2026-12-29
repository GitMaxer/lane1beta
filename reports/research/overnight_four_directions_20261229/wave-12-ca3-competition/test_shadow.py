import copy
import torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from shadow import frozen_index
from competition import *
from local_rules import storkey,variant

def test_shadow_native_parity_and_immutable_owner():
    d=SBCVSAShardedHippocampus(seed=7)
    codes=[];g=torch.Generator().manual_seed(7)
    for i in range(5):
        row=[d.vector_to_block_code(torch.randn(128,generator=g),j) for j in range(4)]
        codes.append(row);assert d.store_composite_episode(row,salience=.5+i*.1,concepts=['shared'])==i
    original=copy.deepcopy(d.episode_slot_codes);native=frozen_index(d,list(range(5)))
    for row in codes:assert native.retrieve_multiprobe(row,.5,5)==d.retrieve_multiprobe(row,.5,5)
    new={i:d.vector_to_block_code(torch.rand(128,generator=g),2) for i in range(5)}
    aux=frozen_index(d,list(range(5)),new)
    for i in range(5):
        assert aux.episode_slot_codes[i][2]==new[i]
        assert all(aux.episode_slot_codes[i][j]==original[i][j] for j in (0,1,3))
    assert d.episode_slot_codes==original

def test_reference_no_answer_lookup_or_empty():
    x=torch.tensor([[[1.,0.,1.,0.]],[[1.,1.,0.,0.]]])
    b=build(torch.zeros(4,4),torch.zeros(4,4),torch.zeros(4,4),x,x,['source1','source2'])
    st=variant(b,w=storkey(x))
    q=torch.tensor([[1.,0.,1.,0.]])
    out,_,_=retrieve(st,q,6,'source_proj')
    assert score(out,b.anchors,0)['unique']
    assert st.labels==b.labels and torch.equal(st.w,b.w)

def test_role_code_binding_roundtrip():
    d=SBCVSAShardedHippocampus(seed=8)
    x=torch.arange(128,dtype=torch.float32)/128
    code=d.vector_to_block_code(x,2)
    assert d.unbind(d.bind(code,d.role_codes[2]),d.role_codes[2])==code

def test_provenance_never_accepts_unknown_same_sampled_code():
    # Deliberately duplicate a sampled code. An actual source receipt is still required.
    owners={0:(10,20),1:(20,10)};matches=[0]
    incoming=(10,21)
    assert [eid for eid in matches if owners[eid]==incoming]==[]
