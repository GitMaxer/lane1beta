"""Fresh public scoped route using legacy Law after actual independent guard withdrawal."""
import json
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt,_id
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import Law
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scope_router import read
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];held=w.held[24:25];src=KnowledgeBody('review-legacy-guard',sorted({i for s in f+c+held for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');w.install(src,held,(0,1),'held');g=make(src,seed,'flat').body;root=View(g);scope=ScopedAccess(root,'lab');go=KnowledgeBody('review-legacy-guard-independent',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');guard=Guard.make(obs,tuple(sorted(map(member,guard_s))),17);law,_=Law.train(scope,17,guard,'rule',seed);s=held[0];a=(_id('lab',s.tag+'-event-0'),);b=(_id('lab',s.tag+'-event-1'),);d=json.loads(read(root,(law,),a,b,s.target_pred));print('baseline',d['chosen']['status'],guard.current(),law.current(),flush=True);pin=next(iter(go._active.values()))[0];print('independent commit',obs.body.write((Revoke(_receipt(pin)),)).status,flush=True)
try:d=json.loads(read(root,(law,),a,b,s.target_pred));print('fresh route after guard withdrawal',d['chosen']['status']if d['chosen']else 'refused',guard.current(),law.current(),flush=True)
except ValueError as ex:print('legacy route refused',ex)
