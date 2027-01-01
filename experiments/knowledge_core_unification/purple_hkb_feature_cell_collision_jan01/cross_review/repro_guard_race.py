"""Deterministic reentrancy test of independent guard revision DURING issue.
Only test-process class interception; actual source Revoke operation. No repo write.
"""
import json
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import issue
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import Spec
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];held=w.held[24:25]
src=KnowledgeBody('review-guard-race',sorted({i for s in f+c+held for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');w.install(src,held,(0,1),'held');g=make(src,seed,'flat').body;root=View(g);scope=ScopedAccess(root,'lab');go=KnowledgeBody('review-independent-guard',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');guard=Guard.make(obs,tuple(sorted(map(member,guard_s))),17);law,_=EnrolledLaw.train(scope,17,guard,'rule',seed);qs=((request(held[0]),17),);print('baseline',json.loads(issue(scope,law,qs))['results'][0]['result']['status'],law.current(),flush=True)
old=Spec.predict;done=[]
def hook(self,x):
 out=old(self,x)
 if self is law.spec and not done:
  done.append(True);pin=next(iter(go._active.values()))[0];change=obs.body.write((Revoke(_receipt(pin)),));print('independent source changes DURING issue',change.status,'law_current',law.current(),flush=True)
 return out
Spec.predict=hook
try:
 try:raw=issue(scope,law,qs);print('issued status',json.loads(raw)['results'][0]['result']['status'],'law_current_at_return',law.current(),'main_view_current',scope.current(),flush=True)
 except ValueError as e:print('changed guard proof refused',str(e),flush=True)
finally:Spec.predict=old
print('fresh issue',json.loads(issue(scope,law,qs))['results'][0]['result']['status'])
