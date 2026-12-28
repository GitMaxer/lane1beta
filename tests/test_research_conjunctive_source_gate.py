from ziwago.research.conjunctive_source_gate import ConjunctiveSourceGate
def test_context_gate_only_real_positive():
    p=ConjunctiveSourceGate(1.,1.,1.,0.)
    docs={1:[1,2,3],2:[1,2,4]};inv={1}
    native=[dict(dht_episode_id=1,status="positive",prefix_mismatch_count=0,strength=.5)]
    assert p.select(docs,[1,2,3],native,inv)==1
    assert p.select(docs,[1,3],native,inv) is None
    assert p.select(docs,[1,2,4],native,inv) is None
    assert p.select(docs,[1,2,3],[],inv) is None
