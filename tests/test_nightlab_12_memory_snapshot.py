"""Portable memory restore cannot inherit receiver's legacy derived adjacency."""
import io
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _wire(snapshot):
    buffer=io.BytesIO()
    torch.save(snapshot,buffer)
    buffer.seek(0)
    return torch.load(buffer,weights_only=True)


def _dht(start=0):
    d=SBCVSAShardedHippocampus(shard_capacity=2,seed=5+start)
    d.next_ep_id=start
    for i in range(2):d.store_composite_episode([(i,)*16]*4)
    return d


@pytest.mark.parametrize('reuse',[False,True])
def test_legacy_missing_reverse_cache_never_inherits_receivers_adjacency(reuse):
    source=_dht();receiver=_dht(10)
    source_before=_sha(source)
    assert source._ppr_incoming=={1:{0},0:{1}}
    assert receiver._ppr_incoming=={11:{10},10:{11}}
    snapshot=export_runtime_tree(source)
    # The reverse index is optional legacy metadata, not a graph owner.
    snapshot['attributes'].pop('_ppr_incoming')
    portable=_wire(snapshot)
    fresh=load_runtime_tree(None,_wire(snapshot))
    old_receiver=receiver
    receiver=load_runtime_tree(receiver,portable,_reuse_current_tensors=reuse)
    assert receiver is old_receiver
    assert _sha(receiver)==data_sha256(portable)==_sha(fresh)
    assert not hasattr(receiver,'_ppr_incoming')
    # Real capacity eviction and write rebuild against the restored graph.
    assert receiver.store_composite_episode([(2,)*16]*4)==fresh.store_composite_episode([(2,)*16]*4)==2
    assert set(receiver.episodes_vsa)=={1,2}
    assert all(v in receiver.episodes_vsa for row in receiver.ppr_adj.values() for v in row)
    assert receiver._ppr_incoming==fresh._ppr_incoming=={2:{1},1:{2}}
    assert _sha(receiver)==_sha(fresh)
    assert receiver.ppr_associative_recall(seed_episode_ids=[1])==fresh.ppr_associative_recall(seed_episode_ids=[1])
    assert _sha(source)==source_before


def _memory(seed,start):
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=seed)
    h=d.episodic;h.vsa_dht.next_ep_id=start;h.vsa_dht.shard_capacity=3
    for i in range(3):
        ec=torch.ones(1,32);ec[0,0]=-0.0
        dg=torch.zeros(1,96);dg[0,i]=1.;dg[0,-1]=-0.0
        ca3=torch.zeros(1,64);ca3[0,i]=1.;ca3[0,-1]=-0.0
        q=torch.arange(64,dtype=torch.float);q[0]=-0.0
        assert d.store_episode(ec,dg,ca3,.1+i*.1,.2,concepts=['a',str(i)],
          language_payload={'query':q,'target_ids':[i+3],'key':str(i),
                            'cortical_traces':{0:torch.tensor([-0.,1.])}},
          chronology={'source_sha256':'a'*64,'trajectory_id':'t','step':i,
                      'tick':i,'previous_tick':i-1 if i else None})
    return d


@pytest.mark.parametrize('reuse',[False,True])
def test_valid_portable_dual_memory_signed_zero_and_source_ownership(reuse):
    source=_memory(7,0);receiver=_memory(9,10)
    portable=_wire(export_runtime_tree(source));before=_sha(source)
    assert data_sha256(portable)==before
    restored=load_runtime_tree(receiver,portable,_reuse_current_tensors=reuse)
    assert restored is receiver and _sha(restored)==before
    h=restored.episodic
    for row in h.episodes:
        assert torch.signbit(row[0][0,0]) and torch.signbit(row[1][0,-1])
        assert torch.signbit(row[2][0,-1]) and torch.signbit(row[5]['query'][0])
        assert torch.signbit(row[5]['cortical_traces'][0][0])
    h.episodes[0][5]['query'][0]=2.
    h.episodes[0][5]['cortical_traces'][0][0]=3.
    h.vsa_dht.link_episodes(0,2,1.0)
    assert _sha(source)==data_sha256(portable)==before
    assert _sha(restored)!=before
    # Mutating loaded memory must not mutate the serialized owner.
    cold=load_runtime_tree(None,portable)
    assert _sha(cold)==before and torch.signbit(cold.episodic.episodes[0][5]['query'][0])
