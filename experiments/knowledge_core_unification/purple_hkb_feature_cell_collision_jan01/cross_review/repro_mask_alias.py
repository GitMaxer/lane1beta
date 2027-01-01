"""Mutable externally provided Cells.raw alias bypasses exact enrollment exclusion."""
import json
from dataclasses import replace
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.consolidation import Guard
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.enrolled import EnrolledLaw,mask_for
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.law import issue
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import Cells
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.tape import flat
seed=287851;w=World(seed);f=w.fit[:160];c=w.cal[:64];guard_s=w.held[:24];s=f[0];probe=replace(s,tag='probe-'+s.tag,ids=tuple('probe-'+i for i in s.ids),partition='validate');src=KnowledgeBody('review-mask-alias',sorted({i for s in f+c+[probe] for i in s.ids}),SCHEMA,deep_limit=4096);w.install(src,f,(0,1,2),'fit');w.install(src,c,(0,1,2),'cal');w.install(src,[probe],(0,1),'independent-probe');g=make(src,seed,'flat').body;scope=ScopedAccess(View(g),'lab');go=KnowledgeBody('review-guard-mask-independent',sorted({i for s in guard_s for i in s.ids}),SCHEMA,deep_limit=4096);w.install(go,guard_s,(0,1,2),'guard');obs=make(go,seed+1,'flat');guard=Guard.make(obs,tuple(sorted(map(member,guard_s))),17)
try:
 mask=Cells(bytearray(mask_for(scope,17).raw));law,_=EnrolledLaw.train(scope,17,guard,'rule',seed,mask=mask);qs=((request(probe),17),);before=json.loads(issue(scope,law,qs))['results'][0]['result']['status'];d=law.digest;print('initial',before,law.current(),probe.cell in law.selection.cells,flush=True);i=flat(probe.cell);mask.raw[i//8]&=~(1<<(i%8));print('after alias mutation',law.current(),law.digest==d,probe.cell in law.selection.cells,json.loads(issue(scope,law,qs))['results'][0]['result']['status'],flush=True)
except ValueError as ex:print('mutable mask refused',ex)
