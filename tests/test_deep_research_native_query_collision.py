import pytest
from tools.probes.deep_research.native_query_collision import collision_stages,STAGES

def row(target,query,input,feature,logits,event=True):
    return dict(target=target,eventful=event,**dict(zip(STAGES,[c*64 for c in (query,input,feature,logits)])))

def test_collision_localized_and_eventless_excluded():
    data=[row(1,"a","a","b","b"),row(2,"c","b","b","b"),row(3,"d","c","c","c",False)]
    r=collision_stages(data)
    assert r["stages"][STAGES[0]]["unique"]==3
    assert r["stages"][STAGES[2]]["unique"]==1
    assert r["stages"][STAGES[2]]["conflicting_pairs"]==1
    assert r["stages"][STAGES[2]]["observed_raw_correct_upper_bound"]==1
    assert r["eventless_rows"]==1 and not r["release_permitted"]

def test_bad_digest_refused():
    with pytest.raises(ValueError):collision_stages([row(1,"x","a","a","a")])
