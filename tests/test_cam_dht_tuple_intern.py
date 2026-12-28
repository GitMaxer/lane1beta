from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.research.cam_dht_version import _bank_digest
from ziwago.research.cam_dht_tuple_intern import intern_native_dht_codes

def test_actual_native_immutable_tuple_intern_exact():
    h=SBCVSAShardedHippocampus(n_blocks=16,block_len=64)
    a=tuple(range(16));b=tuple(range(16,32))
    for _ in range(8):h.store_composite_episode([a,b,a,b],salience=.8,ca1_mismatch=.2)
    d=_bank_digest(h);cue=h.episode_slot_codes[0];before=h.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=3)
    r=intern_native_dht_codes(h,expected_sha256=d,disposable=True)
    assert r["after"]["unique_tuple_owners"]<r["before"]["unique_tuple_owners"]
    assert _bank_digest(h)==d and h.retrieve_multiprobe(cue,ca1_mismatch=.25,top_k=3)==before
