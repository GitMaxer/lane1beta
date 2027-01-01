import copy
from fractions import Fraction as F
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture,synthetic
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate,remaining,finish
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual
from experiments.knowledge_core_unification.yellow.y564.frontier import solve_current,detached_plan
from experiments.knowledge_core_unification.yellow.y585.epoch import replay_residual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair


def make(seed=58501,multiple=1.):
    q,m,tt=fixture(seed)
    for t,gain in zip(tt,(.10,.5,1.5,2.0)):t.w_syn.mul_(gain)
    h=q.packet.h();g=choose(h>0,(7,)*4,(True,)*4,active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=multiple)
    l=begin(q,m,100,p.budget,p.scale);s=start(p,100)
    ss=choices(p,s,(True,)*4)[0]['subset'];s,r=synthetic(p,s,ss)
    ll=append_epoch(q,m,l,g,p,[r]);_,seen=validate(q,m,ll)
    assert seen.any() and not np.array_equal(seen,h>0)
    return q,m,tt,g,p,[(g,p,[r])],ll


def build_rows(p,s,safe,mode='correct'):
    rows=[]
    while s.status=='running':
        ss=max(choices(p,s,safe),key=lambda a:len(a['subset']))['subset']
        s,r=synthetic(p,s,ss,mode=mode);rows.append(r)
    return rows


def test_baseline_equivalent_and_tamper():
    q,m,tt,g,p,ep,l=make(multiple=2.);safe=(True,)*4;w=solve_current(q,m,l,tt,safe)
    assert w['result']['status']=='baseline_feasible'
    d=detached_plan(q,m,l,tt,safe,w);pp=d['plan'];rows=build_rows(pp,start(pp,l.next_tick-1),safe)
    new=replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,w,rows)
    gg=remaining(q,m,l,(7,)*4,safe)['geometry'];cc,bp=build_residual(q,m,l,gg,tt)
    assert pp==bp and new==append_epoch(q,m,l,gg,bp,rows) and finish(q,m,new)['max_error']<1e-4
    bad=copy.deepcopy(w);bad['result']['selected']['mass_units']+=1;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
    with pytest.raises(ValueError):replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,bad,rows)
    with pytest.raises(ValueError):replay_residual(q,m,100,p.budget,p.scale,ep,tt,(False,True,True,True),w,rows)
    with pytest.raises(ValueError):replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,w,rows[:1]+rows)
    with pytest.raises(ValueError):replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,w,[])
    with pytest.raises(ValueError):replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,w,build_rows(pp,start(pp,l.next_tick-1),safe,'sham'))


def test_true_alternate_at_fixed_initial_budget():
    # Strong/weak synthetic trees; use fixed nominal initial budget rather
    # than resealing a prefix. Search over deterministic test seeds only.
    found=False
    for seed in range(58501,58531):
        q,m,tt,g,p,ep,l=make(seed)
        for block in (1,2,3):
            safe=tuple(z!=block for z in range(4));w=solve_current(q,m,l,tt,safe)
            if w['result']['status']!='alternate_detached_feasible':continue
            found=True;d=detached_plan(q,m,l,tt,safe,w);pp=d['plan'];rows=build_rows(pp,start(pp,l.next_tick-1),safe)
            v0,seen=validate(q,m,l);before=q.packet.payload
            new=replay_residual(q,m,100,p.budget,p.scale,ep,tt,safe,w,rows);f=finish(q,m,new)
            assert np.array_equal(f['values'][seen],v0[seen]) and f['max_error']<1e-4 and not f['physical_authority'] and new.budget==l.budget and q.validate(m).payload==before
            assert unpair(new.spent)<=unpair(p.budget) and new.next_tick==l.next_tick+len(rows)
            return
    assert found,'fixed synthetic alternate fixture not found'
