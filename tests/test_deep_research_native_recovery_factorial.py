"""Pure paired receipt semantics; actual native factorial is a separate BPE probe."""
from copy import deepcopy
import pytest
from tools.probes.deep_research.native_recovery_factorial import compare_arm,ARMS


def row(k,event=False,eos=False,correct=False,ticks=3):
    return dict(case_id=k,family_id=k,physical_ticks=ticks,empty=not correct,immediate_eos=eos,
                content_exact=correct,completed_correct=correct,learned_eos=eos or correct,
                raw_decisions=[dict(eventful=event)])

def report(*rows):return dict(observed_rollout_receipts_verified=True,rows=list(rows))

def test_event_recovery_without_answer_is_not_candidate_pass():
    old=report(row("A"),row("B"))
    new=report(row("A",event=True,eos=True,ticks=4),row("B"))
    r=compare_arm(old,new)
    assert r["eventful_cases"]["gained"]==1 and r["immediate_eos"]["gained"]==1
    assert r["completed_correct"]["gained"]==0 and not r["diagnostic_candidate_pass"]
    assert "no_new_completed_correct_case" in r["veto_reasons"] and "immediate_eos_regression" in r["veto_reasons"]
    assert not r["release_permitted"]

def test_positive_control_requires_new_correct_and_bounded_cost():
    old=report(row("A"),row("B",event=True,correct=True))
    good=report(row("A",event=True,correct=True,ticks=4),row("B",event=True,correct=True))
    r=compare_arm(old,good)
    assert r["diagnostic_candidate_pass"] and not r["release_permitted"]
    expensive=deepcopy(good);expensive["rows"][0]["physical_ticks"]=100
    assert "physical_tick_ratio_over_two" in compare_arm(old,expensive)["veto_reasons"]
    loss=report(row("A",event=True,correct=True),row("B"))
    assert "lost_completed_correct_case" in compare_arm(old,loss)["veto_reasons"]

def test_invalid_or_unpaired_receipt_refused():
    a=report(row("A"))
    for bad in (report(row("B")),report(row("A"),row("A")),dict(rows=a["rows"]),report(row("A",ticks=0))):
        with pytest.raises(ValueError):compare_arm(a,bad)
    assert {(x.extra_windows,x.release) for x in ARMS}=={(0,False),(0,True),(1,False),(1,True)}
