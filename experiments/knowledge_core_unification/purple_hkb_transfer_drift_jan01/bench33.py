import json,time,statistics,tracemalloc
from pathlib import Path
from hashlib import sha256
from bench29 import theta,prof,reachable_numeric
from source33 import *
from guard33 import *
from transfer32 import fit_policy,model_result,prepare_transfer
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic,graph_bridge,Direct
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
def evaluate(result,w,row):
 expected=w['bridge_pairs'][row['expected']][0] if row['expected'] is not None else None;prefer=result.get('preferred');ok=result['status']=='proposal_only' and prefer==expected and expected is not None;false=result['status']=='proposal_only' and not ok
 return dict(correct=bool(ok),false=bool(false),expected=expected)
def run(cap,cal,seed):
 w,carrier_ns=prof(lambda:build(seed));a,boot_ns=prof(lambda:CarrierAdapter(w,theta()));bp,bns=prof(lambda:BridgePublic(FactorPublic(a)));view,vns=prof(lambda:CompatibilityView(cap,cal,bp));public=GuardPublic(view);t=w['drift_type'];targetkey=w['bridge_pairs'][t][0];out=[];prior={};initial={}
 print('held',seed,w['mode'],'drift',w['drift_type'],'rival',w['rival_type'],flush=True)
 def it():yield 'initial',();yield from phases(w)
 for phase,ops in it():
  delta=None;commit_ns=sync_ns=rebind_ns=None;stale=None
  if ops:
   old=a.state;bsha=bp.index.roster_sha;change,commit_ns=prof(lambda:w['body'].write(ops));require(change.status=='source_and_memory_current','actual source drift commit failed')
   q0=next(iter(prior.values()))[1];oldwire=next(iter(prior.values()))[0];r=json.loads(public.solve(q0));require(r['result']['status']=='explicit_rebind_required' and r['result']['preferred'] is None and not public.verify(oldwire,q0),'stale current guard allowed proposal before source follow');stale=True
   before=len(w['body'].owner._journal);delta,sync_ns=prof(bp.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(w['body'].owner._journal)==before,'actual external drift source replay')
   require(json.loads(public.solve(q0))['result']['status']=='explicit_rebind_required','guard silently re-admitted on source sync')
   reb,rebind_ns=prof(view.rebind);require(reb['status']=='current' and not reb['source_replayed'] and len(w['body'].owner._journal)==before,'guard rebind replayed source')
   if phase=='same_cas_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0] and bsha==bp.index.roster_sha,'actual drift ABA changed M/dir or bridge roster')
  require(view.current() and cal.current()=='current','frozen actual calibration/current compatibility guard invalid')
  f=CarrierAdapter(w,theta());ib=BridgePublic(FactorPublic(f));iv=CompatibilityView(cap,cal,ib);require(iv.manifest_sha==view.manifest_sha,'independent current guard manifest mismatch');flat=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);d=Direct(f);receiver=GuardPublic(iv);rows=[];prior={}
  for row in focus(w,phase):
   cue=TransferCue(path_cue(w,row['pair']),w['s1'],row['measurement']);prep,pn=prof(lambda:prepare_transfer(bp,cue));base,bn=prof(lambda:model_result(cap,prep,'sparse'));absolute,an=prof(lambda:guarded(view,prep,base,'absolute'));disc,dn=prof(lambda:guarded(view,prep,base,'discriminative'))
   results=dict(unguarded=base,absolute=absolute,discriminative=disc);score_ns=dict(unguarded=bn,absolute=an,discriminative=dn)
   for arm in ('sparse','orthogonal','dense_ridge','local_permutation','raw_exemplar','identity','shuffled_sparse'):
    v,vn=prof(lambda:pertype_result(cal,prep,arm));results['pertype_'+arm]=v;score_ns['pertype_'+arm]=vn
   fg,fgn=prof(lambda:graph_bridge(f,ib.index,cue.path,flat,d.route));cf,cfns=prof(lambda:prepare_transfer(ib,cue,fg));require(prep['status']==cf['status'] and prep['path']==cf['path'] and prep['keys']==cf['keys'],'independent full packed graph mismatch');fb=model_result(cap,cf,'sparse');require(base==fb and absolute==guarded(iv,cf,fb,'absolute') and disc==guarded(iv,cf,fb,'discriminative'),'independent full packed current guard mismatch')
   for arm in ('sparse','orthogonal','dense_ridge','local_permutation','raw_exemplar','identity','shuffled_sparse'):require(results['pertype_'+arm]==pertype_result(cal,cf,arm),'independent current per-type calibrated exact score mismatch')
   wire,wn=prof(lambda:guarded_frame(view,cue,prep,base,disc));rv,rn=prof(lambda:receiver.solve(cue));require(wire==rv,'independent current public guard proof mismatch');prior[row['i']]=(wire,cue)
   evals={arm:evaluate(r,w,row) for arm,r in results.items()};relevant=t in row['pair'];source_blocked=prep['status']!='current'
   if phase=='initial':initial[row['i']]=dict(results=results,path_result=prep['path_result'],exemplar=tuple(view.entries[k].wire() for k in prep['keys']))
   else:
    # Non-relevant source candidate pair must retain current decisions even when a different local bridge drifts.
    if not relevant:require(results==initial[row['i']]['results'] and prep['path_result']==initial[row['i']]['path_result'],'unrelated bridge transfer changed')
    if phase in ('restore_sparse','restore_swap','restore_uniform','restore_input','reacquire_bridge','same_cas_aba'):require(results==initial[row['i']]['results'] and prep['path_result']==initial[row['i']]['path_result'],'explicit restored current compatible source changed access result')
   if relevant and prep['status']=='current':
    for mode,r in (('absolute',absolute),('discriminative',disc)):
     if not view.entries[targetkey].compatible[mode+'_compatible']:require(r['preferred'] is None and targetkey in r['blockers'] and r['rank']==base['rank'],'guard dropped rival or accepted unqualified source domain')
   if phase=='weak_bridge' and relevant:require(disc['preferred'] is None and base['preferred'] is None,'unqualified actual bridge source ranked')
   drifted=row['i'] in w['drift_measurements'] and phase in ('swap_drift','uniform_drift','coherent_wrong_input');adversarial=row['adversarial'] or (phase=='coherent_wrong_input' and drifted)
   rows.append(dict(i=row['i'],variant=row['variant'],pair=row['pair'],expected_type=row['expected'],adversarial=adversarial,drifted=drifted,relevant=relevant,source_status=prep['status'],path_result=prep.get('path_result'),results=results,eval=evals,frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),path_prep_ns=pn,packed_graph_prep_ns=fgn+cfns,score_ns=score_ns,wire_ns=wn,receiver_ns=rn))
   if (phase=='initial' and row['i'] in (0,2,7,10)) or (phase in ('swap_drift','uniform_drift','coherent_wrong_input','restore_uniform','weak_bridge','same_cas_aba') and relevant and row['expected']==t and row['variant']=='clean'):Path(f'example-{seed}-{phase}-{row["i"]:02d}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.m,a.records,bp.index.records,view.entries));require(refs==({'raw':1,'compact':0} if w['mode']=='raw' else {'raw':0,'compact':1}),'duplicate numeric M in guarded transfer')
  p=dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,bridge_roster_sha=bp.index.roster_sha,guard_manifest_sha=view.manifest_sha,guard_records=tuple(e.wire() for e in view.entries.values()),fit_policy_sha=cap.policy_sha,guard_policy_sha=cal.policy_sha,delta=delta,source_commit_ns=commit_ns,local_sync_ns=sync_ns,guard_rebind_ns=rebind_ns,stale_rebind_required=stale,guard_manifest_B=len(view.manifest),guard_heap_B=heap((view.entries,view.manifest),set()),numeric_authority_refs=refs,rows=rows)
  out.append(p);cnt={arm:(sum(r['eval'][arm]['correct'] for r in rows if not r['adversarial']),sum(r['eval'][arm]['false'] for r in rows if not r['adversarial'])) for arm in ('unguarded','absolute','discriminative','pertype_local_permutation')};e=view.entries.get(targetkey);compat=e.compatible if e else None;print('phase',seed,phase,cnt,'compat',None if compat is None else (compat['absolute_compatible'],compat['discriminative_compatible']),flush=True)
  Path(f'world-{seed}.json').write_text(json.dumps(dict(seed=seed,mode=w['mode'],drift_type=t,rival_type=w['rival_type'],carrier_ns=carrier_ns,factor_boot_ns=boot_ns,bridge_boot_ns=bns,guard_boot_ns=vns,phases=out),indent=1,sort_keys=True))
 return w,public,TransferCue(path_cue(w,w['panel'][0]['pair']),w['s1'],w['panel'][0]['measurement'])
def main():
 cap,evidence=fit_policy();require(cap.policy_sha=='d41183ae6e1a81f78b87cd8de2a1f8371c6e22c2d2d55245942a83f64188a9fd','W32 frozen source policy mismatch')
 (cal,ce),t=prof(lambda:calibrate_guard(cap));Path('guard-policy.json').write_text(json.dumps(dict(guard_policy_sha=cal.policy_sha,fit_policy_sha=cap.policy_sha,region_cal_ns=t,policy=cal.policy),indent=1,sort_keys=True))
 for v in ce:Path(f'guard-cal-{v["seed"]}.json').write_text(json.dumps(v,indent=1,sort_keys=True))
 print('guard calibration',cal.policy_sha,cal.policy['absolute'],flush=True)
 last=None
 for seed in FRESH:last=run(cap,cal,seed)
 w,public,cue=last;old=public.solve(cue);s=cal.supports[0];sid=s.refs[0].source_ids[0];pin=s.body.owner._active[sid][0]
 from experiments.knowledge_core_unification.hkb.body import _receipt
 change=s.body.write((Revoke(_receipt(pin)),));require(change.status=='source_and_memory_current','actual guard-cal support revoke failed');require(cal.current()=='support_invalidated' and not public.verify(old,cue),'guard calibration withdrawal not invalidated');r=json.loads(public.solve(cue));require(r['result']['preferred'] is None and r['result']['status']=='explicit_rebind_required','unqualified guard calibration got learned proposal')
 try:public.view.rebind()
 except ValueError:pass
 else:raise ValueError('invalid calibration explicit rebind accepted')
 Path('guard-support-revoke.json').write_text(json.dumps(dict(source_id=sid,state=s.body._state(),refusal=r,guard_policy=cal.policy_sha,fit_policy=cap.policy_sha),indent=1));print('actual calibration support revoke retire/rebind refused',flush=True)
if __name__=='__main__':main()
