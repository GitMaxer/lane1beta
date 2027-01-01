"""Mutable externally provided Spec.blobs alias changes calibrated operator with stale digest."""
import json,numpy as np
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw,mask_for
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import issue
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import Spec
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];held=w.held[24:25];src=KnowledgeBody('review-spec-alias',sorted({i for s in f+c+held for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');w.install(src,held,(0,1),'held');g=make(src,seed,'flat').body;scope=ScopedAccess(View(g),'lab');go=KnowledgeBody('review-guard-spec-independent',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');guard=Guard.make(obs,tuple(sorted(map(member,guard_s))),17);trained,_=EnrolledLaw.train(scope,17,guard,'rule',seed);s=trained.spec
try:
 mutable=Spec(s.family,s.shape,s.rank,tuple(bytearray(b)for b in s.blobs));law=EnrolledLaw(scope,17,mask_for(scope,17),mutable,guard);qs=((request(held[0]),17),);before=json.loads(issue(scope,law,qs))['results'][0]['result'];d=law.digest;print('initial',before['status'],before['alpha'],law.current(),flush=True);np.frombuffer(mutable.blobs[0],dtype='<f8')[0]+=.01;after=json.loads(issue(scope,law,qs))['results'][0]['result'];print('after alias mutation',after['status'],after['alpha'],law.current(),law.digest==d,flush=True)
except ValueError as ex:print('mutable model refused',ex)
