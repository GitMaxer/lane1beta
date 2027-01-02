from dataclasses import replace
import pytest
from .nested_closure_verifier import verify_nested_closure
from .test_nested_reasoning import fixture,run,rewrite_dag
from .nested_reasoning import verify_nested_witnesses
from .extraction import ExtractionBudget

@pytest.fixture(params=('set_reference','trie'))
def check(request):
    def run_check(w,r,laws,cap=100000):
        return verify_nested_closure(w,r,laws,owner='owner',total_budget=cap,method=request.param)
    return run_check

def test_full_semantics_not_byte_replay_and_caps(check):
    for kwargs in ({},{'multi':True},{'guard':True},{'guard':True,'missing_guard':True}):
        w,laws=fixture(**kwargs);r=run(w,laws)
        out=check(w,r,laws)
        assert out.ok and out.completeness_verified and not out.exact_replay_verified
        assert out.values==tuple((v.object,v.status) for v in r.values)
        assert not out.execution_permitted
        for cap in (0,1,16,out.work-1):
            x=check(w,r,laws,cap);assert not x.ok and x.work<=cap and not x.values
        assert check(w,r,laws,out.work).ok

def test_missing_value_and_wrong_status_valid_witness_still_fail(check):
    w,laws=fixture(multi=True);r=run(w,laws)
    assert len(r.values)==2
    omitted=replace(r,values=r.values[:1])
    assert verify_nested_witnesses(w,omitted,laws,owner='owner',verification_budget=ExtractionBudget(max_nodes=1024)).ok
    assert check(w,omitted,laws).reason=='incomplete_or_misclassified_endpoint_set'
    assert not check(w,replace(r,status='fact'),laws).ok

def test_missing_reported_empty_competing_slot_fails(check):
    # A missing guard creates no output proof node; omitting the verified
    # empty slot does not make the competing law disappear.
    w,laws=fixture(guard=True,missing_guard=True);r=run(w,laws)
    assert r.status=='unknown'
    slots=tuple(s for s in r.view.slots if (s.subject,s.predicate)!=('a','g'))
    omitted=replace(r,view=replace(r.view,slots=slots))
    assert verify_nested_witnesses(w,omitted,laws,owner='owner',verification_budget=ExtractionBudget(max_nodes=1024)).ok
    assert check(w,omitted,laws).reason=='unreported_or_truncated_demand'

def test_guard_current_conflict_source_forgery_and_stale_fail(check):
    w,laws=fixture(conflict=True);r=run(w,laws)
    assert not check(w,r,laws).ok
    w,laws=fixture();r=run(w,laws)
    forged=rewrite_dag(r,lambda n: replace(n,receipts=(replace(n.receipts[0],source='forged'),*n.receipts[1:]))
                       if n.kind=='observed' and n.claim.predicate=='r' else n)
    assert not check(w,forged,laws).ok
    assert not check(w,replace(r,generation='stale'),laws).ok
