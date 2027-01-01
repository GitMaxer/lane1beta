"""Direct dataclass constructor bypasses Guard.make minimum; disposable actual source."""
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import pin
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];src=KnowledgeBody('review-guard-short',sorted({i for s in f+c for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');g=make(src,seed,'flat').body;scope=ScopedAccess(View(g),'lab');go=KnowledgeBody('review-guard-short-independent',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');m=(member(guard_s[0]),)
try:Guard.make(obs,m,17);print('unexpected factory accepted')
except ValueError as ex:print('factory refuses 1 guard row:',ex)
try:
 short=Guard(obs,m,17,pin(obs));print('raw direct constructor guard current',short.current(),len(short.members),flush=True);law,_=EnrolledLaw.train(scope,17,short,'rule',seed);print('LAW ADMITTED',law.current(),law.guard_metrics,flush=True)
except ValueError as ex:print('admission refused',ex,flush=True)
