"""Actual HKB source journal revisions, additions and revocation for Wave8."""
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from recursive import Session
import world
DEV=(60001,60007);HELD=(60103,60109,60119,60131)
world.DEV=DEV;world.HELD=HELD
SCALE={60001:4,60007:20,60103:20,60109:20,60119:64,60131:64}
STAGES=('unrelated_insert','evidence_revision','endpoint_correction','shared_revoke','hidden_competitor')
def create(seed,n=None):
 return world.create(seed,n=SCALE[seed] if n is None else n)
def raw_for(b,pin):
 for op,raw in reversed(b._journal):
  if op=='write':
   o=decode(raw)
   if o['source']==pin[0]:return o
 raise ValueError('missing actual source row')
def revise(b,pin,**change):
 o=raw_for(b,pin);old=o['revision'];o.update(change);o['revision']=old+1
 return b.write(encode(o),expected_prior=old).receipt
def insert_clone(b,pins,event,**change):
 out=[]
 for pin in pins:
  o=raw_for(b,pin);o.update(change);o['event']=event;o['source']=event+'.'+o['group'];o['revision']=0;out.append(b.write(encode(o)).receipt)
 return out
def step(stage,b,seal,pins,places,roots,mids):
 if stage=='unrelated_insert':
  inserted=insert_clone(b,pins[places[0],'c-2'],'unrelated-new',scope=places[0][0]+'-remote',context='remote',time=19);detail={'added':inserted}
 elif stage=='evidence_revision':
  old=pins[places[0],'c-1'][0];new=revise(b,old);detail={'prior':[old],'new':[new]}
 elif stage=='endpoint_correction':
  olds=pins[places[1],'c-2'];target=roots[0].rsplit('-',2)[0]+'-end-3';news=[revise(b,p,right=target) for p in olds];detail={'prior':olds,'new':news,'new_target':target}
 elif stage=='shared_revoke':
  old=pins[places[0],'b-0'][0];b.revoke(old);detail={'revoked':[old]}
 elif stage=='hidden_competitor':
  target=roots[0].rsplit('-',2)[0]+'-ghost';added=insert_clone(b,pins[places[0],'a-1-one'],'north-new-competitor',right=target);detail={'added':added,'unknown_target':target}
 else:raise ValueError('unknown churn')
 refreshed=seal.reseal(seal.memory.refresh());return refreshed,Session(b,refreshed),detail
