from copy import deepcopy
from itertools import product
import hashlib
import random

import pytest

from tools.probes.dwell_budget_frontier import dwell_frontier


def h(x): return hashlib.sha256(str(x).encode()).hexdigest()


def case(i,values,policy=1):
    identity={"anchor_sha256":h(('anchor',i)),"cue_sha256":h(('cue',i)),
              "runtime_source_sha256":h('source'),"protocol_sha256":h('protocol')}
    return dict(case_id=str(i),policy_ticks=policy,**identity,options=[
        dict(**identity,restored_sha256=identity['anchor_sha256'],
             receipt_sha256=h((i,k)),ticks=k,utility=u,eventful=u>0)
        for k,u in enumerate(values,1)])


def test_nonmonotonic_quality_and_budget_exact():
    cases=[case(0,[0,3,1],2),case(1,[2,5,0],1),case(2,[1,1,6],1)]
    r=dwell_frontier(cases,7,utility_kind='adjudicated_content')
    assert r['preselected_policy']=={'ticks':4,'utility':6}
    assert r['oracle_at_policy_cost']=={'ticks':4,'utility':6,'allocation':[1,2,1]}
    assert r['oracle_at_study_budget']=={'ticks':7,'utility':14,'allocation':[2,2,3]}
    assert r['selection_uses_observed_future_utility']
    assert not r['causal_policy_or_language_quality_claimed']


def test_exhaustive_small_fixtures():
    gen=random.Random(37)
    for count in range(1,6):
        for _ in range(30):
            vals=[[gen.randrange(10) for _ in range(gen.randrange(1,5))] for i in range(count)]
            budget=gen.randrange(count,sum(map(len,vals))+1)
            cases=[case(i,v) for i,v in enumerate(vals)]
            actual=dwell_frontier(cases,budget,utility_kind='adjudicated_content')
            possibilities=[(sum(ks),sum(vals[i][k-1] for i,k in enumerate(ks)),ks)
                           for ks in product(*(range(1,len(v)+1) for v in vals)) if sum(ks)<=budget]
            cost,util,ks=min(possibilities,key=lambda t:(-t[1],t[0],t[2]))
            assert actual['oracle_at_study_budget']=={'ticks':cost,'utility':util,'allocation':list(ks)}
            assert all(a['ticks']<b['ticks'] and a['utility']<b['utility'] for a,b in zip(actual['frontier'],actual['frontier'][1:]))


@pytest.mark.parametrize('bad',['anchor','receipt','restored','gap','event','duplicate','policy','source','budget'])
def test_fails_closed_incomplete_or_unmatched_evidence(bad):
    cases=[case(0,[0,1,0]),case(1,[1,1,0])]
    budget=6
    if bad=='anchor': cases[1]['options'][0]['anchor_sha256']=h('other')
    elif bad=='receipt': cases[1]['options'][0]['receipt_sha256']=cases[0]['options'][0]['receipt_sha256']
    elif bad=='restored': cases[1]['options'][0]['restored_sha256']=h('torn')
    elif bad=='gap': cases[1]['options'].pop(1)
    elif bad=='event': cases[0]['options'][0]['utility']=1
    elif bad=='duplicate': cases[1]['case_id']=cases[0]['case_id']
    elif bad=='policy': cases[1]['policy_ticks']=7
    elif bad=='source': cases[1]['runtime_source_sha256']=h('other')
    elif bad=='budget': budget=1
    with pytest.raises(ValueError):dwell_frontier(cases,budget,utility_kind='native_source_event')
