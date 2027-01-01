"""Independent actual source group/entity/cell attacks and a genuine new fit chain."""
from dataclasses import replace
from pathlib import Path
import sys,json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_fast_tape_jan01.law import rebind
from .benchmark import Arm,prefix_ops,target_ops
from .exchange import issue,verify,scope

def pref(s,group):
 return tuple(Write(paired(s.tag+'-event-'+str(j),group+'-'+z,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j)),None)for j,pred in enumerate((s.before_pred,s.middle_pred))for z in ('red','blue'))
def full_fit(s):return pref(s,'fit')+tuple(Write(paired(s.tag+'-event-2','fit-'+z,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=('lab',s.context,s.time)),None)for z in ('red','blue'))
def run(seed=25017,fit=192,cal=64):
 w=World(seed);ind=w.held[0];ent=replace(w.fit[fit],ids=(w.fit[0].ids[0],)+w.fit[fit].ids[1:],time=320+w.fit[fit].cell[0]);grp=replace(w.fit[fit+1],time=340+w.fit[fit+1].cell[0]);cell=replace(w.fit[fit+2],cell=w.fit[0].cell,context=w.fit[0].context,time=360+w.fit[0].cell[0]);new=w.fit[fit+3]
 o=KnowledgeBody('shared-law-attack-'+str(seed),[i for s in w.fit[:fit+4]+w.cal[:cal]+[ind]for i in s.ids],SCHEMA,deep_limit=2048);w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal')
 a=Arm('shared_integer',o.dumps(),seed);del o;fr=a.fit(seed,(17,));law=a.laws.get(17)
 if law is None:return dict(seed=seed,status='unqualified',fit=fr)
 qs=tuple((request(s),17)for s in (ind,ent,grp,cell));old_scope=scope(a.obs.tape,law);upd=a.update(prefix_ops(ind)+pref(ent,'novel-ent')+pref(grp,'fit')+pref(cell,'novel-cell'))
 assert a.obs.law_ready(law)and scope(a.obs.tape,law)['proof']==old_scope['proof'];frame=a.query(17,qs);statuses=[r['result']['status']for r in frame['frame']['results']];assert statuses==['hypothesis','actual_training_scope_overlap','actual_training_scope_overlap','actual_training_cell_overlap'],statuses
 raw=issue(a.a,law,qs);assert not verify(raw[:-1]+b' ',a.a,law,qs);assert verify(raw,a.a,law,qs)
 # Genuine novel fit chain, not a held target. Old immutable operator and
 # proof cannot be re-bound under new sufficient statistics. Train anew.
 x=a.update(full_fit(new));assert not law.current()and not a.obs.law_ready(law)
 try:rebind(law);raise AssertionError('semantic change admitted by rebind')
 except ValueError:pass
 assert not verify(raw,a.a,law,qs);stale=a.query(17,qs);assert all(r['result']['status']=='stale_or_unqualified_law'for r in stale['frame']['results']);newfit=a.fit(seed+97,(17,));newlaw=a.laws.get(17)
 if newlaw is None:return dict(seed=seed,status='new_fit_unqualified',fit=fr,attack=frame,new_fit=newfit,update=x)
 assert newlaw.current()and newlaw.fit_count==law.fit_count+1 and newlaw.digest!=law.digest;after=a.query(17,qs);assert [r['result']['status']for r in after['frame']['results']]==statuses
 diff=float(np.max(np.abs(np.asarray(after['frame']['results'][0]['result']['weights'])-frame['frame']['results'][0]['result']['weights'])))
 return dict(seed=seed,status='complete',fit=fr,attack=frame,attack_update=upd,new_fit=newfit,new_fit_update=x,stale=stale,after=after,independent_delta=diff,memory=a.memory())
if __name__=='__main__':
 x=run();Path(__file__).with_name('adversarial.json').write_text(json.dumps(x,indent=2)+'\n');print(x['status'],x.get('independent_delta'),flush=True)
