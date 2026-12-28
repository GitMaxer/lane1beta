from ziwago.research.conjunctive_pair_gate import pair_index,select
def test_reused_context_and_items_pair_binding():
    docs={0:[10,20],1:[10,21],2:[11,21],3:[11,22],4:[12,22],5:[12,20]}
    assert pair_index(docs)[0]=={(10,20)}
    c=[dict(dht_episode_id=i,status="positive",prefix_mismatch_count=0,strength=.5) for i in docs]
    assert select(docs,[10,20],c,1,1,0)==0
    assert select(docs,[10,22],c,1,1,0) is None
    assert select(docs,[20],c,1,1,0) is None
