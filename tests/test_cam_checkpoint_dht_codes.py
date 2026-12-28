"""Actual native DHT source code table logical checkpoint roundtrip."""
import pytest,torch,copy
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_checkpoint_dht_codes import pack_dht_checkpoint_payload,unpack_dht_checkpoint_payload

def payload():
    h=SBCVSAShardedHippocampus(n_blocks=16,block_len=64)
    one=tuple(range(16));two=tuple((v+3)%64 for v in range(16))
    h.store_composite_episode([one,two,one,two],salience=.8,ca1_mismatch=.2)
    h.store_composite_episode([one,one,two,two],salience=.7,ca1_mismatch=.2)
    return {"schema_version":"fixture_only","core_runtime_state":{"core":{"life":{"attributes":{"hippo":{"attributes":{"episodic":{"attributes":{"episodes":[],"vsa_dht":export_runtime_tree(h)}}}}}}}}}

def test_dht_exact_table_and_reject():
    p=payload();digest=data_sha256(p)
    q=pack_dht_checkpoint_payload(p)
    assert q["code_storage"].dtype==torch.uint8 and q["references"]>q["code_count"]
    assert data_sha256(unpack_dht_checkpoint_payload(q))==digest
    bad=copy.deepcopy(q);bad["code_storage"][0]=255
    with pytest.raises(ValueError):unpack_dht_checkpoint_payload(bad)
    bad=copy.deepcopy(q);bad["references"]-=1
    with pytest.raises(ValueError):unpack_dht_checkpoint_payload(bad)
