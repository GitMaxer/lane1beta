"""Actual temporal channel, native zero control, no fabricated successor."""
from tools.probes.cam_native_phase28 import run
from ziwago.research.cam_dht_successor import temporal_neighbors_if_scoped

def test_no_scope_and_zero_preserve_native_neighbors():
    a=[(2,.6),(3,.4)]
    assert temporal_neighbors_if_scoped(object(),None,1,a)==a

def test_native_temporal_channel_exact_one_step_and_eviction():
    r=run(11,"train","interleaved")
    known=[x for x in r["rows"] if x["arm"]=="temporal" and x["horizon"]==1 and x["expected_next"] is not None]
    assert len(known)==6 and all(x["actual"]["ranked_episode_ids"][0]==x["expected_next"] for x in known)
    for x in r["rows"]:
        if x["arm"]=="temporal":assert all(x["scope"][0]["path_edge_temporal"])
    ev=run(11,"train","interleaved",capacity=1)
    assert not ev["edges"]
    assert all(x["actual"]["ranked_episode_ids"]==[7] for x in ev["rows"] if x["arm"]=="temporal")
