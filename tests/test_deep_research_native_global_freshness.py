from dataclasses import replace
import pytest
from tools.probes.deep_research.native_global_freshness import capture_global_fence,qualify_global_freshness,fresh_current_votes
from test_deep_research_native_knowledge_journal import Fixture,OTHER

def test_global_projection_revalidates_current_without_selecting_a_key():
    f=Fixture()
    a,=f.commit(f.write("S",17))
    b,=f.commit(f.write("S",18,begin=4,previous=a.version_sha256))
    c,=f.commit(f.write("S2",19,key=OTHER))
    fence=capture_global_fence(f.j,valid_at=5)
    q=f.d.episode_slot_codes[b.claim.native_episode_id]
    f.w.close(f.d,expected_revision=f.w.revision)
    r=qualify_global_freshness(f.h,fence,q)
    assert r["eligible_ids"]==[1,2] and not r["execution_permitted"]
    # Revalidate live binding; no fallback to obsolete A.
    f.h.episodes[1][5]["target_ids"][0]=20
    r=qualify_global_freshness(f.h,fence,q)
    assert r["eligible_ids"]==[2]
    with pytest.raises(ValueError):qualify_global_freshness(f.h,replace(fence,expected_head="b"*64),q)

def test_actual_current_vote_provenance_never_reconstructs_lower_vote():
    raw={7:.4,8:.6,9:.8}
    diag=dict(retained_previous_tick=False,recalled_episode_ids=[1,2],recall_scores=[.3,.4],
       vote_winning_episode_ids={7:[1],8:[2],9:[1,2]},vote_owner_episode_ids={7:[1,2],8:[2],9:[1,2]})
    r=fresh_current_votes(raw,diag,[1,2],[.3,.4],[2])
    assert dict(r.retained_votes)=={8:.6,9:.8} and not r.execution_permitted
    assert not fresh_current_votes(raw,diag,[1,2],[.3,.5],[2]).retained_votes
    diag["retained_previous_tick"]=True
    assert not fresh_current_votes(raw,diag,[1,2],[.3,.4],[2]).retained_votes
