"""Fresh actual bridge-domain and measurement source revisions; W32 model frozen."""
import numpy as np
from source32 import *
from experiments.knowledge_core_unification.hkb.body import _receipt
FRESH={80511:(256,4,'persistent'),80513:(512,5,'flat'),80517:(512,6,'raw')}
DRIFT={80511:(0,1),80513:(1,2),80517:(2,0)}
GUARD_CAL=(80501,80503)
def build(seed):
 require(seed in FRESH,'unknown fresh drift seed');HELD.update(FRESH);w=build_held(seed);t,u=DRIFT[seed];w['drift_type']=t;w['rival_type']=u;before,after=w['bridge_fields'][t];rng=np.random.default_rng(seed+805400)
 w['partial_exemplar']=(partial(before,rng,3),partial(after,rng,3));w['swapped_exemplar']=(before,perturb(law(u,before),rng,.02));w['uniform_exemplar']=(uniform(),uniform());changed={}
 for r in w['panel']:
  if not r['adversarial'] and r['expected']==t and r['variant'] in ('clean','noisy','partial'):
   x=random_field(rng);y=perturb(law(u,x),rng,{'clean':.02,'noisy':.12,'partial':.08}[r['variant']])
   if r['variant']=='partial':x=partial(x,rng,2);y=partial(y,rng,2)
   changed[r['i']]=(x,y)
 w['drift_measurements']=changed;return w
def revision(w,event,before,after):
 rows=live(w,event);require(len(rows)>=1,'source event missing for actual revision')
 return tuple(Write(packet(event,r.group,r.left,r.predicate,r.right,before,after,(r.scope,r.context,r.time),revision=r.revision+1),r.revision) for pin,r in rows)
def drift_measurement_ops(w,restore=False):
 out=[]
 for r in w['panel']:
  if r['i'] in w['drift_measurements']:
   fields=r['fields'] if restore else w['drift_measurements'][r['i']];out.extend(revision(w,r['measurement_event'],*fields))
 return tuple(out)
def phases(w):
 t=w['drift_type'];event=f'bridge-exemplar-{t}';stable=w['bridge_fields'][t]
 yield 'stable_sparse',revision(w,event,*w['partial_exemplar'])
 yield 'restore_sparse',revision(w,event,*stable)
 yield 'swap_drift',revision(w,event,*w['swapped_exemplar'])+drift_measurement_ops(w)
 yield 'restore_swap',revision(w,event,*stable)+drift_measurement_ops(w,True)
 yield 'uniform_drift',revision(w,event,*w['uniform_exemplar'])+drift_measurement_ops(w)
 yield 'restore_uniform',revision(w,event,*stable)+drift_measurement_ops(w,True)
 yield 'coherent_wrong_input',drift_measurement_ops(w)
 yield 'restore_input',drift_measurement_ops(w,True)
 pin,row=live(w,event)[0];yield 'weak_bridge',(Revoke(_receipt(pin)),)
 c0=w['axes'][0][0];dest=w['axes'][0][t+1];x=w['xs'][w['s1']];before,after=stable;yield 'reacquire_bridge',(Write(packet(event,f'{w["tag"]}-new-current-bridge-witness',c0,BRIDGE[t],dest,before,after,(w['tag'],x,1)),None),)
 rep=KnowledgeBody.loads(w['body'].owner.dumps());ops=tuple(Write(packet('temporary-drift-aba',f'drift-aba-{g}',c0,BRIDGE[t],dest,before,after,(w['tag']+'-outside',x,1)),None) for g in (0,1));pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_aba',ops+tuple(Revoke(x) for x in pins)
def focus(w,phase):
 if phase=='initial':return w['panel']
 t=w['drift_type'];affected=[r for r in w['panel'] if not r['adversarial'] and t in r['pair'] and r['expected'] is not None and (r['expected']==t or r['variant']=='clean')]
 unaffected=[r for r in w['panel'] if not r['adversarial'] and t not in r['pair'] and r['variant']=='clean']
 return tuple(affected+unaffected)
