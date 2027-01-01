"""Fresh learned domain law and actual factor source on one persistent authority.
No retained author truth in public model. Factor cues are synthetic input,
expected held law truth separate. Native runtime not modified.
"""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request,field
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_patch_bank_jan01.bank import heap
from fixture27 import new_target,new_descriptor,live_event,packet,target_key,EMPTY
from search27 import panel
from carrier29 import CarrierAdapter
from public29 import FactorPublic,FactorCue
from bench29 import reachable_numeric
from fixture import combined

def timed(fn):
 t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3
def run(seed,rep):
 (lw,fw,c,l),boot=timed(lambda:combined(seed,False,rep))
 active=c.domains.active();samples=[next(s for s in lw.held if slot(s.cell)==i)for i in active]
 qs=tuple((request(s),8)for s in samples)
 lw.install(lw.truth,samples,(2,),'held-truth')
 fc={x['kind']:FactorCue.from_panel(x,fw['width'])for x in panel(fw)}
 reads=(_probe(target_key(fw['tag'],*fw['chosen'])).wire(),)
 rows=[];prev=None;last=None
 def panel_step(name,kinds=('old','missing_combo','distant'),write=None):
  nonlocal prev,last
  cues=tuple(fc[k]for k in kinds);raw,ms=timed(lambda:c.exchange(reads,cues,qs));ok,vm=timed(lambda:c.verify(raw,reads,cues,qs));assert ok;frame=json.loads(raw);st=c.current_source()
  # Fresh independent factor receiver/rebuild uses exactly same source
  # object, not another source or raw numeric M. No source write.
  if st[1]is not None and not c.factor.retired:
   f,t=timed(lambda:FactorPublic(CarrierAdapter(dict(body=c.factor.body,tag=fw['tag'],width=fw['width']),c.factor.a.theta)))
   for cue,z in zip(cues,frame['factor_resonances'],strict=True):assert json.loads(f.propose_factor(cue).wire())==z
   full_ms=t
  else:full_ms=None
  for x in frame['factor_resonances']:assert not x['source_authority']and not x['execution_permitted']
  near=0;worst=0.;statuses={}
  for s,x in zip(samples,frame['domain_hypotheses']['results'],strict=True):
   r=x['result'];statuses[r['status']]=statuses.get(r['status'],0)+1
   assert not r['execution_permitted']and x['blue']['source_authority']==False
   if r['status']=='hypothesis':
    e=float(np.max(np.abs(np.asarray(r['weights'])-field(factual(lw.truth,_probe(request(s).target)))[8][1])));near+=e<1e-6;worst=max(worst,e)
  rows.append(dict(phase=name,state=st,law_status=statuses,law_near=near,law_max_error=worst,
       factor_status=dict(zip(kinds,(x['status']for x in frame['factor_resonances']),strict=True)),source_fact=frame['source_reads'][0]['body']['factual']['status'],
       source_geometry=frame['source_reads'][0]['body']['geometry']['status'],audit_ms=ms,verify_ms=vm,independent_factor_rebuild_ms=full_ms,
       write=write,reachable_numeric=reachable_numeric(c),heap=heap(c),source_journal_size=len(c.body.owner._journal),model_heap=c.domains.size()))
  if st[1]is not None:assert reachable_numeric(c)==dict(raw=0,compact=1)
  last=frame;prev=(raw,cues)
  return rows[-1]
 def write(ops):
  state=c.current_source();n=len(c.body.owner._journal);old=prev
  change=c.write(tuple(ops));assert change['actual_receipt_mutations']==len(c.body.owner._journal)-n==c.current_source()[0]-state[0]
  assert not change['source_replayed'];assert not c.verify(old[0],reads,old[1],qs)
  return change
 panel_step('initial');handles=c.domains.state.handles;roots=c.domains.tape.roots_for(8)
 ops=prefix_ops(samples,'held-prefix')+new_target(fw,fw['future']['combo'])
 z=write(ops);assert z['domain']['invalidated_domains']==()and c.domains.tape.roots_for(8)==roots and all(x is y for x,y in zip(handles,c.domains.state.handles))
 q=panel_step('combined_source_acquire',write=z);assert q['law_near']==len(samples)and q['factor_status']['missing_combo']=='candidate_only'
 # Actual factor-only correction. Law facts and capability handles remain
 # exactly current; changed factor field requires independent source proof.
 key=fw['chosen'];ct,p,o=key;prior=live_event(fw,key);v=fw['revised_field'];eid=prior[0][1].event
 ops=tuple(Write(packet(eid,row.group,o,p,row.right,EMPTY,v,(fw['tag'],ct,0),revision=row.revision+1),row.revision)for pin,row in prior)
 z=write(ops);assert z['domain']['invalidated_domains']==()and all(x is y for x,y in zip(handles,c.domains.state.handles))
 q=panel_step('factor_correction',('old_revised','missing_combo','distant'),z);assert q['law_near']==len(samples)and q['factor_status']['old_revised']=='candidate_only'
 # Actual law source pin revision, factor candidate reissued on new epoch
 # although its source-local data remain untouched.
 i=active[0];s=next(s for s in lw.fit if slot(s.cell)==i);z=write(revision(s,1,0,.2,restore=True));assert z['domain']['invalidated_domains']==(i,)
 q=panel_step('law_source_pin_stale',('old_revised','missing_combo','distant'),z);assert q['law_near']==len(samples)-1 and q['factor_status']['old_revised']=='candidate_only'
 assert all(c.domains.state.handles[j]is handles[j]for j in active if j!=i);assert not handles[i].current()
 conf=c.domains.confirm();assert conf['admitted']==(i,)
 q=panel_step('law_explicit_requal',('old_revised','missing_combo','distant'),conf);assert q['law_near']==len(samples)
 # Real source ambiguity, own factor only. Retained law remains valid.
 ops=(Write(packet('weak-combined-factor','other-single-witness',o,p,fw['tag']+'-other-target',EMPTY,fw['base_fields'][o],(fw['tag'],ct,0)),None),)
 z=write(ops);q=panel_step('factor_weak_competitor',('old_revised','missing_combo','distant'),z);assert q['law_near']==len(samples)and q['factor_status']['old_revised']!='candidate_only'
 rv=tuple(Revoke(_receipt(pin))for pin,row in c.body.owner._active.values() if row.event=='weak-combined-factor');z=write(rv);q=panel_step('factor_revoke_competitor',('old_revised','missing_combo','distant'),z);assert q['law_near']==len(samples)and q['factor_status']['old_revised']=='candidate_only'
 # Actual hard-cap commit: source fact committed, geometry unavailable.
 # Source descriptor+new target, explicit recovery budget requested.
 new=fw['future']['identity'];ident=new[2];ops=new_descriptor(fw,'object',ident)+new_target(fw,new);c.body.combined_budget=c.body.allocation()['combined']
 z=write(ops);assert z['source_change']=='source_committed_memory_pending'
 q=panel_step('pending_source',('new_identity','old_revised','distant'),z);assert q['law_status']=={'pending_memory':len(samples)}and all(x=='pending_memory'for x in q['factor_status'].values())
 z=c.resume(budget=100000000);q=panel_step('explicit_recovery',('new_identity','old_revised','distant'),z);assert q['law_near']==len(samples)and q['factor_status']['new_identity']=='candidate_only'
 return dict(seed=seed,representation=rep,training_fit=l.fit_count,cal=l.cal_count,active=active,held=len(qs),boot_ms=boot,rows=rows)
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed,rep in ((286101,'flat'),(286103,'compact')):
  r=run(seed,rep);out.append(r);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,rep,[(x['phase'],x['law_near'],x['factor_status'])for x in r['rows']],flush=True)
