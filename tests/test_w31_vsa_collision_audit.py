"""Actual native CPU source and synthetic constructor; no G3/checkpoint claims."""
import itertools
import json
import torch

from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cognition.language.role_vsa import token_code_to_projector_column
from ziwago.cognition.language.trace_role_geometry import (
    RoleTraceBatch, apply_native_role_gate,
)
from tools.probes.vsa_collision_audit import (
    audit_native_codes, role_binding_rank_ceiling, unrank_fixed_weight,
    candidate_combinadic_code,
)


def test_native_unresolved_source_counterexample(tmp_path):
    vocab={f"token{i}":i for i in range(2900)}
    vp=tmp_path/"vocab.json";mp=tmp_path/"merges.txt"
    vp.write_text(json.dumps(vocab));mp.write_text("#version: 0.2\n")
    e=CompositionalVSABPEEncoder(str(vp),str(mp),seed=19)
    ids=[2127,2383,2639,2895]
    assert all(e.decompose_to_base_tokens(i)==[i] for i in ids)
    bins=[e._token_bins(i) for i in ids]
    assert not torch.equal(bins[0],bins[1])
    sdr=[e.encode_token_id(i) for i in ids]
    assert all(torch.equal(x,sdr[0]) for x in sdr)
    projections=[e.project_token_to_cortex(i) for i in ids]
    assert all(torch.equal(x,projections[0]) for x in projections)
    init=[token_code_to_projector_column(x,516) for x in sdr]
    assert all(torch.equal(x,init[0]) for x in init)
    result=audit_native_codes(e,ids)
    assert result["fallback_count"]==4
    assert result["all_raw_sdr"]["lost_distinct_identities"]==3
    assert result["all_raw_sdr"]["uniform_isolated_top1_ceiling"]==.25
    assert result["all_raw_sdr"]["examples"]==[ids]


def test_role_pooling_erases_module_permutation_at_fixed_support():
    role=torch.zeros(1,8,256)
    for m in range(8):role[0,m,5*m:5*m+5]=1
    variant=role.roll(1,dims=1)
    assert not torch.equal(role,variant)
    assert torch.equal(role.sum(1),variant.sum(1))
    features=torch.arange(516,dtype=torch.float32)[None,:]
    mesh=torch.ones(1,2,256)
    event=torch.tensor([True])
    a=apply_native_role_gate(features,RoleTraceBatch(mesh,event,role))
    b=apply_native_role_gate(features,RoleTraceBatch(mesh,event,variant))
    assert torch.equal(a,b)
    assert torch.equal(token_code_to_projector_column(role[0],516),
                       token_code_to_projector_column(variant[0],516))
    q=role_binding_rank_ceiling(40)
    assert q["module_pooling_rank"]==256 and q["module_pooling_nullity"]==1792
    assert q["local_binding_jacobian_rank_upper_bound"]==39


def test_combinadic_subsets_are_bijective_in_small_complete_space():
    expected=set(itertools.combinations(range(8),3))
    assert {unrank_fixed_weight(i,8,3) for i in range(len(expected))}==expected


def test_proposed_injective_module_across_reference_nonbase_ids():
    result={candidate_combinadic_code(i) for i in range(2048,50257)}
    assert len(result)==48209
    assert all(len(s)==5 and len(set(s))==5 and 0<=s[0]<s[-1]<256 for s in result)


def test_exact_feature_equivalence_limits_any_deterministic_readout():
    import math
    import pytest
    from tools.probes.vsa_collision_audit import exact_feature_equivalence_ceiling
    # Eventful identical feature classes with 2:1 conflicting labels, a second
    # 1:1 conflict, and one unambiguous class; signed zero not a separate state.
    x=torch.tensor([[1.,-0.],[1.,0.],[1.,0.],[0.,1.],[0.,1.],[1.,1.],[1.,-0.]])
    y=torch.tensor([0,0,1,1,2,2,9])
    valid=torch.tensor([True]*6+[False])
    with pytest.raises(ValueError,match="unambiguous"):
        exact_feature_equivalence_ceiling(x,y,valid)
    r=exact_feature_equivalence_ceiling(x,y,valid,unambiguous_targets_declared=True)
    assert r["feature_only_top1_ceiling"]==pytest.approx(4/6)
    assert r["feature_only_nll_floor"]==pytest.approx(
        (-2*math.log(2/3)-math.log(1/3)+2*math.log(2))/6)
    assert r["conflicting_classes"]==2
    assert r["eventless_positions"]==1 and r["positions_in_conflicting_classes"]==5
