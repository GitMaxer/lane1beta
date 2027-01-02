"""Component tests of the exact-positive rubric, no native generation proof."""
import pytest
from .positive import evaluate,caps,schedule,SEEDS


def score(position,prefix,winner,event=True):
    return dict(position=position,prefix=prefix,event=event,winner=winner,ids=list(range(9)),score_values=[1. if i==winner else 0. for i in range(9)],score_sha='a'*64)


def physical(i):return dict(position=i,ticks=4,mesh_event=True,zone_spikes=[1,0],mesh_final_zone_counts=[1,0])


def test_exact_positive_only_nonempty_earned_eos_actual_scores_and_events():
    r=dict(tokens=[7],finish='learned_eos',scores=[score(0,[],7),score(1,[7],8)],physical=[physical(0),physical(1)])
    assert evaluate(r,7)['qualified']
    assert not evaluate(r,6)['qualified']
    assert not evaluate({**r,'tokens':[]},7)['qualified']
    assert not evaluate({**r,'finish':'token_budget'},7)['qualified']
    assert not evaluate({**r,'scores':[score(0,[],7),score(1,[7],8,False)]},7)['qualified']
    assert not evaluate({**r,'physical':[physical(0),dict(physical(1),mesh_event=False)]},7)['qualified']
    assert not evaluate({**r,'physical':[physical(0),dict(physical(1),mesh_final_zone_counts=[0,0])]},7)['qualified']


def test_original_schedule_six_lessons_only_both_fixed_seeds():
    for seed in SEEDS:
        rows=list(schedule(seed));assert len(rows)==6 and [r[0] for r in rows]==list(range(1,7))
        assert sorted(r[1] for r in rows)==[0,0,0,1,1,1]
        assert {r[2] for r in rows}=={(0,2,4),(1,3,4)}


def test_literal_equalization_uses_only_common_positive_existing_slot():
    k=(0,1,0,'object');j=(0,2,0,'relation');a=[dict(key=k,cap=.1),dict(key=j,cap=.2)];b=[dict(key=k,cap=.08),dict(key=j,cap=0.)]
    assert caps(a,b)=={k:pytest.approx(.064)}
