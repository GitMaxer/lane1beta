import pytest
from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder, merge_role_bindings_for_utterance

def test_explicit_same_observed_source_span_wins():
    utterance='store sealed folder inside cabinet'
    b=ThetaGammaRoleFillerBinder()
    implicit={'directory':'folder'}
    explicit={'archive':'folder'}
    assert b.rewrite_utterance_to_canonical_for_ca3(utterance,dict(implicit,**explicit))=='store sealed directory inside cabinet'
    result=merge_role_bindings_for_utterance(utterance,implicit,explicit)
    assert result==explicit
    assert b.rewrite_utterance_to_canonical_for_ca3(utterance,result)=='store sealed archive inside cabinet'

def test_no_explicit_preserves_implicit_and_distinct_spans():
    p='folder branch'
    old={'directory':'folder','tree':'branch'}
    assert merge_role_bindings_for_utterance(p,old,None)==old
    assert merge_role_bindings_for_utterance(p,old,{})==old
    assert merge_role_bindings_for_utterance(p,old,{'archive':'Folder'})=={'tree':'branch','archive':'Folder'}

def test_unicode_casefold_is_not_source_identity():
    assert merge_role_bindings_for_utterance('Straße Strasse',{'street':'Straße'},{'road':'Strasse'})=={'street':'Straße','road':'Strasse'}
    assert merge_role_bindings_for_utterance('folder',{'directory':'folder'},{'archive':'different'})=={'directory':'folder','archive':'different'}

def test_explicit_conflict_on_observed_span_refused():
    with pytest.raises(ValueError,match='conflicting explicit roles'):
        merge_role_bindings_for_utterance('folder',{}, {'archive':'folder','directory':'Folder'})

def test_different_length_overlaps_unchanged():
    p='new folder'
    old={'directory':'folder'};new={'archive':'new folder'}
    assert merge_role_bindings_for_utterance(p,old,new)=={'directory':'folder','archive':'new folder'}
