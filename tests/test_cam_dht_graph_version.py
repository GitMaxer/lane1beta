"""Actual PPR induced graph and native retained language cue gate."""
from tools.probes.cam_native_phase26 import run

def test_actual_graph_and_retained_language_scope():
    r=run(17)
    assert len(r["graph"])==360 and len(r["language"])==192
    assert any(x["ppr"]["multi_hop_chain_ids"] for x in r["graph"] if x["mode"]=="context")
    assert all(not x["ppr"]["concept_chain"] for x in r["graph"])
    assert any(x["receipts"] and x["receipts"][0]["retained"] for x in r["language"])
    assert any(x["scoped_votes"] for x in r["language"])
    assert all(not x["scoped_votes"] for x in r["language"] if x["decision"]["status"]!="known")
