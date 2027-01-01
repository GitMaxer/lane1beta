from dataclasses import replace
import pytest
from experiments.knowledge_core_unification.yellow.y521.authority import Scope,select
from experiments.knowledge_core_unification.yellow.y534.dual_guard import Group,candidate,close
S=Scope('a'*64,'b'*64,'c'*64,'g','d'*64,'e'*64,(0,0),'f'*64);G=Group(S,'0'*64,'integrated.native_tick_snapshot.v2',True,True)
def c(sub,full=None):
 return candidate(group=G,subset=sub,action_sha='1'*64,frame_sha='2'*64,branch_sha='3'*64,qualified=tuple(z in sub for z in range(2)),branch_mass=(len(sub),4),tonic_units=0,restored_root_sha=G.root_sha,restored_rng=S.rng_sha,restored_clock=S.clock,restored_full_sha=full)
def go(cs,**kw):
 d=dict(current_scope=S,current_root_sha=G.root_sha,no_external_callback=True,quiescent_credit=True,branch_remaining=(1,1),tonic_remaining=0);d.update(kw);return close(G,cs,**d)
def test_dual_never_claims_full_or_actual():
 a=c((0,),S.state_sha);b=c((0,1));x,r=go([a,b]);assert x==b and r['full_per_candidate_count']==1 and r['root_per_candidate_count']==2 and r['intermediate_full_scope']=='not_fully_observed' and r['full_group_boundary'] and not r['physical_authority']
 with pytest.raises(ValueError):select(S,[b],branch_remaining=(1,1),tonic_remaining=0)
def test_fail_closed_boundary():
 a=c((0,))
 for kw in (dict(current_scope=replace(S,state_sha='4'*64)),dict(current_root_sha='5'*64),dict(no_external_callback=False),dict(quiescent_credit=False)):
  with pytest.raises(ValueError):go([a],**kw)
def test_full_control_mismatch():
 with pytest.raises(ValueError):c((0,),'4'*64)
 x,r=go([c((0,),S.state_sha)]);assert r['intermediate_full_scope']=='verified' and not r['physical_authority']
