import pytest
from merge_policy import explicit_priority
from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder

@pytest.mark.parametrize('implicit,explicit,expected',[
 ({'directory':'folder'},{'archive':'folder'},{'archive':'folder'}),
 ({'directory':'Folder','other':'item'},{'archive':'folder'},{'other':'item','archive':'folder'}),
 ({'a':'x'},{'a':'y'},{'a':'y'}),
 ({'a':'x'},{},{'a':'x'}),
 ({},{'a':'x'},{'a':'x'}),
 ({'старый':'Порт'},{'новый':'порт'},{'новый':'порт'}),
])
def test_priority(implicit,explicit,expected):
    assert explicit_priority(implicit,explicit)==expected

def test_explicit_conflict():
    with pytest.raises(ValueError):explicit_priority({}, {'archive':'folder','directory':'Folder'})

def test_native_rewrite_uses_first_equal_length_claim():
    b=ThetaGammaRoleFillerBinder();p='store sealed folder inside cabinet'
    implicit={'directory':'folder'};explicit={'archive':'folder'}
    native=dict(implicit);native.update(explicit)
    assert b.rewrite_utterance_to_canonical_for_ca3(p,native)=='store sealed directory inside cabinet'
    assert b.rewrite_utterance_to_canonical_for_ca3(p,explicit_priority(implicit,explicit))=='store sealed archive inside cabinet'

def test_native_span_priority_avoids_casefold_false_ownership():
    from merge_policy import span_priority
    p='Straße Strasse'
    implicit={'street':'Straße'};explicit={'road':'Strasse'}
    assert explicit_priority(implicit,explicit)=={'road':'Strasse'}  # too broad
    assert span_priority(p,implicit,explicit)=={'street':'Straße','road':'Strasse'}
    assert span_priority('Folder',{'directory':'folder'},{'archive':'Folder'})=={'archive':'Folder'}
    assert span_priority('folder',{'directory':'folder'},{'archive':'other'})=={'directory':'folder','archive':'other'}
    with pytest.raises(ValueError):span_priority('folder',{}, {'archive':'folder','directory':'Folder'})
