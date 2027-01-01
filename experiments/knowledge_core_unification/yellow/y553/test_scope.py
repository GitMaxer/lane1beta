import numpy as np
from types import SimpleNamespace
from experiments.knowledge_core_unification.yellow.y553.run import gather,DURS,MAX_ROUNDS

def test_earned_only():
 c=SimpleNamespace(encode_text=lambda x:[3],eos_token_id=9);case=dict(id='fit',answer='a',phase='A');t=[dict(source_pin='p')]
 def row(i,sel,event=True):return dict(position=i,id='fit',event=event,native_eventful=event,selected=sel,x=dict(sha=str(i)),scores_sha='s')
 e={};r=dict(case=case,duration=8,transport=t,read=dict(rows=[row(0,4),row(1,9)]));assert gather(c,[r],e) and len(e)==1
 e={};r['read']['rows']=[row(0,3),row(1,9)];assert gather(c,[r],e) and len(e)==2
 e={};r['read']['rows']=[row(0,3,False)];assert not gather(c,[r],e) and not e
 assert DURS==(0,8,24) and MAX_ROUNDS==3


def test_corrective_eos_is_actual_next_event_only():
 c=SimpleNamespace(encode_text=lambda x:[3],eos_token_id=9);case=dict(id='fit',answer='a',phase='B');t=[dict(source_pin='p')]
 def row(i,sel,event=True):return dict(position=i,id='fit',event=event,native_eventful=event,selected=sel,x=dict(sha=str(i)),scores_sha='s')
 r=dict(case=case,duration=8,transport=t,read=dict(rows=[row(0,3),row(1,4)]));e={};assert gather(c,[r],e,corrective=True) and len(e)==2
 z=list(e.values())[-1];assert z['target']==9 and z['corrective_eos_teacher'] and not z['earned_eos'] and z['actual_selected']==4 and z['actual_prefix']==3
 e={};r['read']['rows']=[row(0,4),row(1,9)];assert gather(c,[r],e,corrective=True) and len(e)==1
 e={};r['read']['rows']=[row(0,3),row(1,4,False)];assert gather(c,[r],e,corrective=True) and len(e)==1

def test_fresh_no_preseal_held_and_fixed_search():
 import inspect
 from experiments.knowledge_core_unification.yellow.y553 import capture
 from experiments.knowledge_core_unification.yellow.y547.search import OFFSETS,DRIFT
 assert 'observation(core,held' not in inspect.getsource(capture.run)
 assert '28331,28333,28337' in inspect.getsource(capture.run)
 assert OFFSETS==tuple(range(1,33)) and DRIFT==2e-6
