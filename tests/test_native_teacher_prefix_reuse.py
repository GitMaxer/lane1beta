"""Independent actual owner, no live inference cache or target reuse."""
import pytest
from tools.probes.native_teacher_prefix_reuse import (
    fixture, bounded_trie, study, digest, shared, independently, PROMPT, REFERENCES,
)


def test_real_prefix_tree_and_negative_controls():
    report=study(19,False,controls=True)
    assert report['independent_ticks']==30 and report['shared_ticks']==17
    assert report['unique']==5 and report['repeated']==3
    assert all(r['eventful'] for r in report['rows'])
    assert report['anchor']==report['restored']
    assert report['negative']['reverse_order_exact']
    assert report['negative']['changed_source']=='anchor or tree mismatch'
    assert report['negative']['different_prompt']=='independent raw state or receipt differs'
    assert report['negative']['different_tdr']=='independent raw state or receipt differs'
    assert report['negative']['sibling_failure']=='injected sibling-boundary failure'
    assert all(t>0 for t in report['negative']['failed_control_ticks'])
    assert report['control_ticks']>17
    assert report['tf_free_first_equal']['logits_sha'] and report['tf_free_first_equal']['frames_sha']
    assert not report['tf_free_first_equal']['pre_state'] and not report['tf_free_first_equal']['post_state']
    assert not report['free_reuse_permitted']


def test_silent_exact_reuse_is_not_positive_score():
    report=study(19,True)
    assert report['shared_ticks']==17 and report['independent_ticks']==30
    assert not any(r['eventful'] for r in report['rows'])
    assert report['free_finish']=='no_mesh_event' and not report['free_decisions']
    assert report['anchor']==report['restored']


def test_duplicate_paths_and_mismatched_tree_rejected_before_visits():
    c=fixture(19);before=digest(c)
    with pytest.raises(ValueError,match='duplicate'):bounded_trie(c,['neurons','neurons'])
    oracle=independently(c,PROMPT,REFERENCES)
    with pytest.raises(ValueError,match='anchor or tree'):shared(c,PROMPT,REFERENCES[:2],oracle)
    assert digest(c)==before
