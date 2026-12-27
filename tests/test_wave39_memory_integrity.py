"""Wave39: discrete cortical owner, REM priority, graph mass."""
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.memory.address_diagnostics import audit_dht_ppr_truncation
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _hippo():
    return Hippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),seed=7)


def _store(h, **kwargs):
    q=torch.arange(64).float()
    return h.store_episode(torch.ones(1,32),torch.zeros(1,96),q[None],.1,.1,
        language_payload={'key':'x','query':q,'target_ids':[17],**kwargs})


@pytest.mark.parametrize('traces',[
    {1:torch.ones(4),'1':torch.ones(4)*9},
    {2.7:torch.ones(4)},
    {True:torch.ones(4)},
    {-1:torch.ones(4)},
    {3:'missing'},
    {3:torch.ones(4,dtype=torch.complex64)*(1+2j)},
    {3:torch.empty(0)},
])
def test_bad_cortical_trace_metadata_cannot_mutate_replay_or_DHT(traces):
    h=_hippo();before=_sha(h)
    with pytest.raises(ValueError):_store(h,cortical_traces=traces)
    assert _sha(h)==before


@pytest.mark.parametrize('kwargs',[
    {'query_context':torch.ones(32,dtype=torch.complex64)*(1+2j)},
    {'query_context':torch.ones(32,dtype=torch.float64)*1e300},
    {'query_ca3_prediction':torch.ones(64,dtype=torch.complex64)*(1+2j)},
])
def test_payload_context_and_ca3_cannot_silently_discard_storage_information(kwargs):
    h=_hippo();before=_sha(h)
    with pytest.raises(ValueError):_store(h,**kwargs)
    assert _sha(h)==before


def test_valid_string_trace_ID_preserves_exact_real_payload():
    h=_hippo();trace=torch.arange(4).float()
    assert _store(h,cortical_traces={'2':trace})
    assert torch.equal(h.episodes[0][5]['cortical_traces'][2],trace)


def test_rem_overflow_selection_fails_before_aging_and_combined_sleep_writes():
    h=_hippo();q=torch.arange(64).float()
    for err in (1e100,1e120):
        h.store_episode(torch.ones(1,32),torch.zeros(1,96),q[None],err,.1)
    before=_sha(h);calls=[]
    with pytest.raises(ValueError,match='REM episode priority'):
        h.rem_recombine()
    assert _sha(h)==before
    with pytest.raises(ValueError,match='REM episode priority'):
        h.sleep_cycle(lambda *args:calls.append(args),adenosine=.9,ach=.1,rem=True)
    assert calls==[] and _sha(h)==before


def _graph():
    d=SBCVSAShardedHippocampus()
    for i in range(3):d.store_composite_episode([(i,)*16]*4)
    return d


def test_ppr_finite_edge_sum_overflow_preserves_mass_and_reachable_ranking():
    d=_graph()
    d.link_episodes(0,1,1e308,bidirectional=False)
    d.link_episodes(0,2,1e308,bidirectional=False)
    before=_sha(d)
    r=d.ppr_associative_recall(seed_episode_ids=[0],damping=.85,max_iters=1,top_k=3)
    assert r['ranked_episode_ids']==[1,2,0]
    assert r['ranked_scores']==pytest.approx([.425,.425,.15])
    assert _sha(d)==before


def test_opt_in_ppr_pruning_diagnostic_is_read_only_and_bounds_finite_horizon():
    d=_graph()
    d.link_episodes(0,1,1e8,bidirectional=False)
    before=_sha(d)
    r=audit_dht_ppr_truncation(d,[0],max_iters=8,top_k=1)
    assert _sha(d)==before
    assert all(s['observed_l1_difference'] <= s['analytical_l1_bound']+1e-12
               for s in r['steps'])
    assert r['pruned_edge_visits'] <= r['full_edge_visits']
    # Certified membership only asserts top set when score margin suffices.
    if r['top_membership_margin_condition']:
        assert set(r['pruned_top_ids'])==set(r['full_top_ids'])


def test_bf16_native_bipolar_constant_after_batch_rounding_never_writes_engram():
    h=_hippo()
    x=torch.ones(2,64,dtype=torch.bfloat16)
    x[0,0]=1+1/128
    assert x.float().mean(0).unique().numel()==2
    assert h._binarize(x).unique().tolist()==[1.0]
    before=_sha(h)
    h.ca3_store(x)
    assert h.n_stored==0 and _sha(h)==before
    h.ca3_store_pair(torch.arange(64,dtype=torch.float),x)
    assert _sha(h)==before


def test_floating_nonconstant_population_can_still_have_degenerate_threshold():
    h=_hippo();x=torch.ones(64,dtype=torch.bfloat16);x[0]=1+1/128
    assert x.unique().numel()==2 and h._binarize(x).unique().numel()==1
    before=_sha(h);h.ca3_store(x)
    assert h.n_stored==0 and _sha(h)==before


def test_fp64_writer_information_is_not_lost_by_fp32_admission_cast():
    h=_hippo();x=torch.ones(64,dtype=torch.float64);x[0]=1+1e-12
    assert x.float().unique().numel()==1 and h._binarize(x).unique().numel()==2
    h.ca3_store(x)
    assert h.n_stored==1 and torch.count_nonzero(h.w_ca3)==4032
