"""Regressions on actual memory owners and their public entry points."""
from copy import deepcopy

import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus, MergedLaplaceBank, ThetaClock
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.memory.laplace import LaplaceBank
from ziwago.memory.working import SilentWorkingMemory
from ziwago.organism.trainer_handoff import data_sha256


def _sha(owner):
    return data_sha256(export_runtime_tree(owner))


def _hippo():
    return Hippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), seed=1)


def _dht():
    dht = SBCVSAShardedHippocampus(shard_capacity=8)
    codes = [tuple((i+s)%64 for i in range(16)) for s in range(4)]
    for _ in range(6):
        dht.store_composite_episode(codes)
    return dht, codes


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('explicit_seed',[False,True])
def test_contextual_replay_receipt_matches_actual_work_and_query_once(reverse, explicit_seed):
    dht,codes = _dht()
    seed = [0] if explicit_seed else None
    ranked = dht.ppr_associative_recall(seed_episode_ids=seed, query_slot_codes=codes)['ranked_episode_ids']
    if reverse:
        ranked.reverse()
    original = dht.retrieve_multiprobe
    calls=[]
    def counted(*a,**kw):
        result=original(*a,**kw)
        calls.append(result['inspected_records'])
        return result
    dht.retrieve_multiprobe=counted
    out=dht.route_contextual_replay(cue_modality='retro' if reverse else 'temporal_sequence',
                                    seed_episode_ids=seed, query_slot_codes=codes)
    assert len(calls)==1 and out['silent_compute_records_inspected']==sum(calls)
    n=out['replayed_episode_count']
    assert out['ranked_replay_candidates']==ranked
    assert out['replayed_episode_sequence']==ranked[:n]
    assert len(out['replayed_episode_sequence'])==n < len(ranked)
    assert dht.gamma_tick_counter==5*n
    assert out['replay_unbind_fidelity']==1.0


def test_ghost_edge_write_rejected_without_state_change_and_legacy_ghost_filtered():
    dht,codes=_dht()
    before=deepcopy(vars(dht))
    with pytest.raises(ValueError):
        dht.link_episodes(0,999,weight=9999)
    assert vars(dht)==before
    with pytest.raises(ValueError):
        dht.link_episodes(0,1,weight=float('nan'))
    assert vars(dht)==before
    expected=dht.ppr_associative_recall(seed_episode_ids=[0])
    dht.ppr_adj[0][999]=9999.
    dht.ppr_adj[999]={0:1.}
    dht.concept_to_episodes['orphan']=[999]
    # Inject a stale secondary bucket membership: it costs an inspection,
    # but does not become an address result.
    bucket=dht._lsh_bucket(codes[0]); dht.shard_buckets[0][bucket].append((999,codes[0],9999.))
    assert dht.ppr_associative_recall(seed_episode_ids=[0])==expected
    assert dht.ppr_associative_recall(seed_episode_ids=[999])['status']=='no_seed'
    assert dht.ppr_associative_recall(seed_concepts=['orphan'])['status']=='no_seed'
    assert 999 not in dht.retrieve_multiprobe(codes)['top_episode_ids']
    out=dht.route_contextual_replay(seed_episode_ids=[999])
    assert out['replayed_episode_count']==0 and dht.gamma_tick_counter==0


def _legacy_rem(h, one_dim=True):
    erows=[torch.ones(32),torch.ones(32)*2]
    drows=[torch.ones(96),torch.ones(96)]
    crows=[torch.ones(64),torch.ones(64)*0.7]
    h.episodes=[(e if one_dim else e[None],d if one_dim else d[None],c if one_dim else c[None],err,.1)
                for e,d,c,err in zip(erows,drows,crows,[.8,.1])]
    h.episode_epochs=[0,1]


def test_legacy_rank_one_rem_has_same_weights_and_report_as_batch_one():
    a,b=_hippo(),_hippo();_legacy_rem(a);_legacy_rem(b,False)
    assert a.rem_recombine()==b.rem_recombine()
    for name in ('w_ca3_seq','w_semantic_graph','w_semantic_graph_consolidated','concept_salience','concept_salience_floor'):
        assert torch.equal(getattr(a,name),getattr(b,name))
    assert a.episode_epochs==b.episode_epochs==[1,2]


@pytest.mark.parametrize('bad_ca3',[torch.ones(63),torch.full((64,),float('nan')),torch.ones(2,64)])
def test_rem_malformed_legacy_bank_cannot_write_or_age(bad_ca3):
    h=_hippo();_legacy_rem(h)
    ep=h.episodes[1];h.episodes[1]=(ep[0],ep[1],bad_ca3,*ep[3:]);h.episode_epochs=[0]
    before=_sha(h)
    with pytest.raises(ValueError):
        h.rem_recombine()
    assert _sha(h)==before


@pytest.mark.parametrize('bad_arg',['ach','adenosine','valence','salience_boost'])
@pytest.mark.parametrize('dual',[False,True])
def test_invalid_waking_scalars_not_admitted_before_owner_or_clock_changes(bad_arg,dual):
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=1) if dual else _hippo()
    params={'ach':.8,'adenosine':.2,'valence':.1,'salience_boost':.0};params[bad_arg]=float('nan')
    before=_sha(h)
    with pytest.raises(ValueError):
        (h.tick if dual else h.step)(torch.ones(1,32),**params)
    assert _sha(h)==before


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0.,-1.])
def test_invalid_theta_configuration_not_committed(bad):
    clock=ThetaClock();clock.step()
    before=vars(clock).copy()
    with pytest.raises(ValueError):
        clock.configure('fast',bad)
    assert vars(clock)==before
    with pytest.raises(ValueError):
        ThetaClock(freq_hz=bad)


@pytest.mark.parametrize('kind',[LaplaceBank,MergedLaplaceBank])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_laplace_mixed_precision_reset_restores_configured_decay_exact(kind,dtype):
    bank=kind(2); original=bank.alphas.clone()
    bank.step(torch.ones(1,2,dtype=dtype))
    assert torch.equal(bank.alphas,original.to(dtype))
    bank.step(torch.ones(1,2,dtype=torch.float32))
    assert torch.equal(bank.alphas,original)
    assert torch.equal(bank.step(torch.zeros(1,2)),original.expand(-1,1,2))
    before=_sha(bank)
    with pytest.raises(ValueError):
        bank.step(torch.ones(1,2,dtype=torch.int64))
    assert _sha(bank)==before


@pytest.mark.parametrize('pattern',[torch.ones(1),torch.ones(2,1),torch.full((4,),float('nan'))])
def test_working_memory_broadcast_or_nonfinite_write_not_admitted(pattern):
    wm=SilentWorkingMemory(4);before=_sha(wm)
    with pytest.raises(ValueError):
        wm.write(pattern)
    assert _sha(wm)==before


def test_empty_working_memory_cue_never_counts_as_activity_with_negative_threshold():
    wm=SilentWorkingMemory(4,threshold=-1)
    wm.write(torch.ones(4))
    assert wm.probe(torch.zeros(4)).active_count==0
    assert wm.probe(torch.ones(4)).active_count==4


@pytest.mark.parametrize("mismatch,expected_calls",[(.4,1),(.1,2),(.8,2)])
def test_dual_verifier_reuses_only_identical_probe_budget(mismatch,expected_calls):
    h=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=1)
    q=torch.ones(1,32);codes=h.episodic.modality_codes(q)
    dht=h.episodic.vsa_dht
    for _ in range(6):
        dht.store_composite_episode(codes)
    original=dht.retrieve_multiprobe; calls=[]
    def counted(*a,**kw):
        result=original(*a,**kw);calls.append(result["n_probes_used"]);return result
    dht.retrieve_multiprobe=counted
    out=h.verify(q,mismatch=mismatch)
    assert len(calls)==expected_calls
    assert out["ppr_status"]=="seeded"
