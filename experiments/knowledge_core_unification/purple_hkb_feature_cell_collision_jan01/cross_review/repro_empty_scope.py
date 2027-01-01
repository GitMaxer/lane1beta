"""Read-only reviewer repro in disposable in-memory source; no repo writes."""
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import World,SCHEMA
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.bench_consolidation import make
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.view import View
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.scoped import ScopedAccess,update_scopes
from experiments.knowledge_core_unification.purple_hkb_feature_cell_collision_jan01.delta import update
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
w=World(994001);ss=w.fit[:2];o=KnowledgeBody('review-empty-scope',sorted({x for s in ss for x in s.ids}),SCHEMA,deep_limit=4096)
for i,s in enumerate(ss):
 for j,p in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
  for grp in ('red','blue'):o.write(paired(s.tag+'-event-'+str(j),str(i)+'-'+grp,s.partition,s.ids[j],p,s.ids[j+1],s.states[j],s.states[j+1],place=('scope-'+str(i),s.context,s.time-2+j)))
g=make(o,994001,'flat').body;v=View(g);sc=tuple(ScopedAccess(v,'scope-'+str(i)) for i in range(2));print('initial',len(v.chains),[len(x.chains) for x in sc]);op=tuple(Revoke(_receipt(p))for p,r in o._active.values() if r.scope=='scope-0' and r.event==ss[0].tag+'-event-2');print('actual source commit',g.write(op).status);nv,_=update(v,g.transition);print('new global current',nv.current(),len(nv.chains),'old current',v.current())
try:
 new,metrics=update_scopes(sc,nv,g.transition);print('scope update success',[(x.scope,len(x.chains),x.current())for x in new],metrics)
except ValueError as ex:print('scope update failed',str(ex))
