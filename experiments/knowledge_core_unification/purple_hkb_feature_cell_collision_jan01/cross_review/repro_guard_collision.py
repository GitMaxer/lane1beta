"""Enrolled guard model-only coverage includes actual currently quarantined cell; legacy excludes."""
import json,numpy as np
from dataclasses import replace
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request,alpha_of
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import issue,Law
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];s=guard_s[0];a=alpha_of(s.states[2][17],s.states[3][17]);shift=.05 if a<.94 else -.05
x1=replace(s,tag='collision1-'+s.tag,ids=tuple('collision1-'+i for i in s.ids),partition='fit');v=dict(s.states[3]);p=np.asarray(s.states[2][17]);v[17]=tuple(map(float,(1-a-shift)*p+(a+shift)*np.roll(p,1)));x2=replace(s,tag='collision2-'+s.tag,ids=tuple('collision2-'+i for i in s.ids),partition='fit',states=(*s.states[:3],v));probe=replace(s,tag='probe-'+s.tag,ids=tuple('probe-'+i for i in s.ids));src=KnowledgeBody('review-guard-collision',sorted({i for s in f+c+[x1,x2,probe] for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');w.install(src,[x1,x2],(0,1,2),'collision');w.install(src,[probe],(0,1),'held-probe');g=make(src,seed,'flat').body;scope=ScopedAccess(View(g),'lab');go=KnowledgeBody('review-guard-collision-independent',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');guard=Guard.make(obs,tuple(sorted(map(member,guard_s))),17);print('actual collision',scope.collision(17,s.cell)[0],flush=True)
try:law,_=EnrolledLaw.train(scope,17,guard,'rule',seed);print('ENROLLED ADMITTED guard coverage',law.guard_metrics,'actual probe status',json.loads(issue(scope,law,((request(probe),17),)))['results'][0]['result']['status'],flush=True)
except ValueError as ex:print('enrolled refused',ex,flush=True)
try:Law.train(scope,17,guard,'rule',seed);print('legacy admitted',flush=True)
except ValueError as ex:print('legacy refuses:',ex,flush=True)
