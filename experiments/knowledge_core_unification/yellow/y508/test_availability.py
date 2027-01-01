import copy
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y508.availability_adapter import target_panel
from experiments.knowledge_core_unification.yellow.y508.availability_train import learned_panel,adaptive_panel,typed_accepted

def p():
 return dict(owner=1,cohort='fit',rows=[dict(stock_event=False,reachable=None,union=None,pre=dict(safe=True,pre_refr_any=True),column=0),dict(stock_event=True,reachable=None,union=True,pre=dict(safe=True,pre_refr_any=False),column=1),dict(stock_event=False,reachable=True,union=True,pre=dict(safe=True,pre_refr_any=True),column=0)],episodes=[])
def test_unknown_not_fabricated_false():
 x=p();assert len(target_panel(x,'stock_event')['rows'])==3;assert len(target_panel(x,'reachable')['rows'])==1;assert len(target_panel(x,'union')['rows'])==2
 assert [r['event'] for r in target_panel(x,'union')['rows']]==[True,True]
def test_pre_refr_gate_conservative_not_sufficient():
 x=p();q=learned_panel(x,'union');assert not q['rows'][0]['pre']['safe'] and q['rows'][1]['pre']['safe'];assert x['rows'][1]['pre']['safe'] # no mutation
def test_unknown_episode_adaptive_refusal():
 x=p();x['episodes']=[dict(owner='1:0',rows=x['rows'])];assert adaptive_panel(x,'union') is None

def test_portable_exact_sealed_neutral():
 import json
 from hashlib import sha256
 from experiments.knowledge_core_unification.yellow.y508.materialize import materialize
 raw=materialize('neutral_seal');assert sha256(raw).hexdigest()=='207aa4942c8c21727b011d89b08d915f7a9abf773f65db5b2cb2d9b2b3f28170'
 d=json.loads(raw);m=d['models']['union']['history']['model'];assert m['identity']=='cab8d7f70c45a3a126f12ca8c8f0e0ee9480f7433e00ecd287477449ad07f776' and m['threshold']==.9977021534407202
 h=json.loads(materialize('neutral_held'));assert h['models']['union']['history']['summary']['tp']==96 and h['models']['union']['history']['summary']['fp']==0

def test_portable_trained_falsification():
 import json
 from hashlib import sha256
 from experiments.knowledge_core_unification.yellow.y508.materialize import materialize
 raw=materialize('trained_seal');assert sha256(raw).hexdigest()=='72da2d0b10bbc4814563df9eb7ea1c762b743c01b9ba6283fc9959638f3b6450'
 h=json.loads(materialize('trained_held'));assert h['attempted_count']==6 and h['admitted_count']==5
 assert h['models']['union']['phys']['summary']['tp']==1759 and h['models']['union']['phys']['summary']['fp']==2
 assert h['models']['union']['recurrent']['summary']['fp']==1 and h['models']['union']['history']['summary']['fp']==5
