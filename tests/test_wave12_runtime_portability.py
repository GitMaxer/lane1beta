import math
from copy import deepcopy
import pytest
import torch
from ziwago.cortex.moe_cortex import (
    _packed_zone_context_host_values, _zone_context_host_values,
    export_runtime_tree,load_runtime_tree,SparselyGatedCorticalMoE)
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus

@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64])
@pytest.mark.parametrize('with_gain',[False,True])
@pytest.mark.parametrize('with_flags',[False,True])
def test_packed_values_match_independent_reads(dtype,with_gain,with_flags):
    a=torch.tensor([-0., .3, .7, 1.],dtype=dtype)[::2]
    b=torch.tensor([.1,.2],dtype=dtype)
    g=torch.tensor([0.,.9],dtype=dtype) if with_gain else None
    f=torch.tensor([True,False]) if with_flags else None
    ref=_zone_context_host_values(a,b,g,f)
    packed=_packed_zone_context_host_values(a,b,g,f)
    assert ref==packed
    assert math.copysign(1,packed[0][0])==-1
    if f is not None:assert all(type(x) is bool for x in packed[2])

def test_mixed_dtype_fallback_no_precision_loss():
    a=torch.tensor([2**53+1],dtype=torch.int64); b=torch.tensor([.1],dtype=torch.float32)
    result=_zone_context_host_values(a,b,None,None)
    assert result[0]==[2**53+1] and type(result[0][0]) is int

@pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA hardware')
def test_cuda_compatible_packed_wrapper():
    a=torch.tensor([.1,.2],device='cuda');b=a+1;g=a*2;f=torch.tensor([True,False],device='cuda')
    assert _zone_context_host_values(a,b,g,f)==(a.cpu().tolist(),b.cpu().tolist(),f.cpu().tolist(),g.cpu().tolist())

def test_derived_dendrite_cache_not_checkpoint_state():
    core=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=32,seed=12)
    d=core.columns[0].dendrite
    original=d._branch_affinity(torch.device('cpu'),torch.float32).clone()
    snapshot=export_runtime_tree(d)
    assert '_branch_mask_key' not in snapshot['attributes']
    assert '_branch_mask_cache' not in snapshot['attributes']
    old=deepcopy(snapshot)
    # A legacy snapshot may carry both a stale identity and a wrong tensor.
    old['attributes']['_branch_mask_key']=0
    old['attributes']['_branch_mask_cache']=torch.full_like(original,7.)
    restored=load_runtime_tree(d,old)
    assert not hasattr(restored,'_branch_mask_cache')
    assert torch.equal(restored._branch_affinity(torch.device('cpu'),torch.float32),original)
    restored.mask.fill_(0)
    changed=restored._branch_affinity(torch.device('cpu'),torch.float32)
    assert torch.equal(changed[0],torch.ones_like(changed[0]))

def test_episode_keys_rebuilt_after_restore():
    h=Hippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64),seed=3)
    ec=torch.ones(1,16);dg=h.dg_code(ec);ca3=torch.relu(dg@h.w_dg_ca3.t())
    p={'query':torch.ones(64),'target_ids':[11],'key':'a'}
    assert h.store_episode(ec,dg,ca3,1.,.1,language_payload=p)
    state=export_runtime_tree(h)
    assert '_episode_keys' not in state['attributes']
    assert '_episode_keys_owner_id' not in state['attributes']
    h2=load_runtime_tree(None,state)
    assert not h2.store_episode(ec,dg,ca3,1.,.1,language_payload=p)
    assert h2._episode_keys=={'a'}
