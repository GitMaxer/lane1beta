import pytest
from tools.probes.deep_research.native_current_source_vote_preview import conservative_vote_intersection

def test_tied_eligible_max_retained_raw_and_stale_max_dropped():
    raw={4:.6,7:.9,9:.4}
    winners={4:[2,3],7:[2],9:[3]}
    owners={4:[2,3],7:[2,3],9:[3]}
    out=conservative_vote_intersection(raw,winners,owners,(2,3),(3,))
    assert out.retained_votes==((4,.6),(9,.4))
    assert out.witnesses==((4,(3,)),(9,(3,)))
    assert (7,.9) not in out.retained_votes
    assert not out.execution_permitted

def test_no_reconstruct_lower_score_or_inject_nonrecalled_id_and_retained_refused():
    raw={4:.5};win={4:[2]};owners={4:[2,3]}
    assert not conservative_vote_intersection(raw,win,owners,[2,3],[3]).retained_votes
    assert not conservative_vote_intersection(raw,win,owners,[2,3],[999]).retained_votes
    assert conservative_vote_intersection(raw,win,owners,[2,3],[2],retained_previous_tick=True).status=="retained_previous_tick_refused"

@pytest.mark.parametrize("bad",[
    ({4:.5},{4:[3]},{4:[2]},[2,3],[2]),
    ({4:.5},{4:[2]},{4:[2,3]},[2],[2]),
    ({4:float("nan")},{4:[2]},{4:[2]},[2],[2]),
    ({4:.5},{4:[]},{4:[2]},[2],[2]),
    ({4:.5},{4:[2]},{4:[2]},[2,2],[2]),
])
def test_malformed_native_ancestry_fails_closed(bad):
    with pytest.raises(ValueError):conservative_vote_intersection(*bad)
