from dataclasses import replace,asdict
import pytest
from experiments.knowledge_core_unification.yellow.y521.authority import Scope,make_preview,select,check_current,compare_committed
S=Scope('a'*64,'b'*64,'c'*64,'gen1','d'*64,'e'*64,(5,5),'f'*64)
def p(sub,q,m=(1,3),t=1):return make_preview(S,sub,'1'*64,'2'*64,'3'*64,q,m,t,S.state_sha,S.rng_sha,S.clock)
def test_select_complete_subset_and_budget():
 a=p((0,),(True,False));b=p((1,),(False,True),(1,4));c=p((0,1),(True,True),(2,3))
 got,s=select(S,[a,b,c],branch_remaining=(1,2),tonic_remaining=5);assert got==b and check_current(S,got,s,current_scope=S)
 got,s=select(S,[a,b,c],branch_remaining=(1,1),tonic_remaining=5);assert got==c
 got,s=select(S,[p((0,1),(True,False))],branch_remaining=(1,1),tonic_remaining=5);assert got is None and s['status']=='wait'
def test_no_stale_or_duplicate_or_fake_rollback():
 a=p((0,),(True,False));got,s=select(S,[a],branch_remaining=(1,1),tonic_remaining=5)
 for x in (replace(S,generation='gen2'),replace(S,field_sha='0'*64),replace(S,clock=(6,6)),replace(S,rng_sha='0'*64)):
  with pytest.raises(ValueError):check_current(S,got,s,current_scope=x)
 with pytest.raises(ValueError):select(S,[a,a],branch_remaining=(1,1),tonic_remaining=5)
 with pytest.raises(ValueError):make_preview(S,(0,),'1'*64,'2'*64,'3'*64,(True,False),(1,3),1,'0'*64,S.rng_sha,S.clock)
def test_no_conversion_to_physical_authority():
 a=p((0,),(True,False));got,s=select(S,[a],branch_remaining=(1,1),tonic_remaining=5)
 r=dict(scope=asdict(S),action_sha=a.action_sha,tick=6,frame_sha=a.preview_frame_sha,branch_sha=a.preview_branch_sha,scope_type='committed_native_receipt')
 assert compare_committed(S,got,s,r)['status']=='exact_preview_parity' and compare_committed(S,got,s,r)['physical_authority'] is False
 r['scope_type']='preview_only'
 with pytest.raises(ValueError):compare_committed(S,got,s,r)

def test_portable_selection_receipt():
 import json
 a=p((0,),(True,False));got,s=select(S,[a],branch_remaining=(1,1),tonic_remaining=5);s=json.loads(json.dumps(s));assert check_current(S,got,s,current_scope=S)
 r=dict(scope=asdict(S),action_sha=a.action_sha,tick=6,frame_sha=a.preview_frame_sha,branch_sha=a.preview_branch_sha,scope_type='committed_native_receipt');r=json.loads(json.dumps(r));assert compare_committed(S,got,s,r)['status']=='exact_preview_parity'
