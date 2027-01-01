import numpy as np
from types import SimpleNamespace
from experiments.knowledge_core_unification.yellow.y516.run import gather,DURS,MAX_ROUNDS

def test_earned_only():
 c=SimpleNamespace(encode_text=lambda x:[3],eos_token_id=9);case=dict(id='fit',answer='a',phase='A');t=[dict(source_pin='p')]
 def row(i,sel,event=True):return dict(position=i,id='fit',event=event,native_eventful=event,selected=sel,x=dict(sha=str(i)),scores_sha='s')
 e={};r=dict(case=case,duration=8,transport=t,read=dict(rows=[row(0,4),row(1,9)]));assert gather(c,[r],e) and len(e)==1
 e={};r['read']['rows']=[row(0,3),row(1,9)];assert gather(c,[r],e) and len(e)==2
 e={};r['read']['rows']=[row(0,3,False)];assert not gather(c,[r],e) and not e
 assert DURS==(0,8,24) and MAX_ROUNDS==3

def test_fresh_capture_no_held_read():
 import inspect
 from experiments.knowledge_core_unification.yellow.y516 import capture
 source=inspect.getsource(capture.run)
 assert 'observation(core,held' not in source
 assert '28161,28163,28167' in source
 assert "'A_fit'" in source

