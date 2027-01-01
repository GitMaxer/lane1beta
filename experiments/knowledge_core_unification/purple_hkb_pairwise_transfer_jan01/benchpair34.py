import json,time,statistics
from pathlib import Path
from hashlib import sha256
from bench29 import theta,prof,reachable_numeric
from sourcepair34 import *
from pair34 import *
from guard33 import guarded
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic,graph_bridge,frame_bridge,dp_strict,Direct
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
ARMS34=('global_unguarded','absolute_global','all3_global','paired_guard_global','paired_primary','direct_winner_diagnostic','pairquery_unguarded','local_pairquery','raw_pairquery','dense_pairquery')
def evaluate(r,w,row):
 expected=w['bridge_pairs'][row['expected']][0] if row['expected'] is not None else None;pref=r.get('preferred');ok=r['status']=='proposal_only' and pref==expected and expected is not None;false=r['status']=='proposal_only' and not ok
 return dict(correct=bool(ok),false=bool(false),expected=expected)
def compute(cal,view,prep):
 base,bn=prof(lambda:model_result(view.cap,prep,'sparse'));absolute,an=prof(lambda:guarded(view,prep,base,'absolute'));all3,tn=prof(lambda:guarded(view,prep,base,'discriminative'));pg,pgn=prof(lambda:pair_guard(view,prep));pq,pqn=prof(lambda:pair_query(cal,prep,'sparse'));direct,dn=prof(lambda:pair_query(cal,prep,'sparse',False));local,ln=prof(lambda:pair_query(cal,prep,'local_permutation'));raw,rn=prof(lambda:pair_query(cal,prep,'raw_exemplar'));dense,en=prof(lambda:pair_query(cal,prep,'dense_ridge'))
 results=dict(global_unguarded=base,absolute_global=absolute,all3_global=all3,paired_guard_global=apply_guard(prep,pg,base),paired_primary=apply_guard(prep,pg,pq),direct_winner_diagnostic=apply_guard(prep,pg,direct),pairquery_unguarded=pq,local_pairquery=local,raw_pairquery=raw,dense_pairquery=dense)
 timing=dict(global_unguarded=bn,absolute_global=an,all3_global=tn,pair_guard=pgn,pairquery=pqn,direct_winner=dn,local_pairquery=ln,raw_pairquery=rn,dense_pairquery=en)
 return results,pg,timing
def semantic(results):
 def clean(v):
  x=dict(v)
  if 'pair_guard' in x:
   g=dict(x['pair_guard']);g['checks']=tuple({k:v for k,v in r.items() if k!='source_fingerprint'} for r in g['checks']);x['pair_guard']=g
  return x
 return {k:clean(v) for k,v in results.items()}
def run(cap,cal,seed):
 w,carrier_ns=prof(lambda:build(seed));a,boot_ns=prof(lambda:CarrierAdapter(w,theta()));bp,bns=prof(lambda:BridgePublic(FactorPublic(a)));view,vns=prof(lambda:CompatibilityView(cap,cal,bp));public=PairPublic(view);t=w['drift_type'];targetkey=w['bridge_pairs'][t][0];out=[];prior={};initial={}
 print('held',seed,w['mode'],'drift',t,flush=True)
 def it():yield 'initial',();yield from phases(w)
 for phase,ops in it():
  delta=None;commit_ns=sync_ns=rebind_ns=None;stale=None
  if ops:
   old=a.state;bsha=bp.index.roster_sha;change,commit_ns=prof(lambda:w['body'].write(ops));require(change.status=='source_and_memory_current','actual source pairwise commit failed')
   oldwire,q0=next(iter(prior.values()));r=json.loads(public.solve(q0));require(r['result']['status']=='explicit_rebind_required' and not public.verify(oldwire,q0),'pairwise stale source guard accepted');stale=True
   before=len(w['body'].owner._journal);delta,sync_ns=prof(bp.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(w['body'].owner._journal)==before,'actual external pairwise source replay')
   require(json.loads(public.solve(q0))['result']['status']=='explicit_rebind_required','guard silently re-admitted');reb,rebind_ns=prof(view.rebind);require(reb['status']=='current' and not reb['source_replayed'] and len(w['body'].owner._journal)==before,'pairwise rebind source replay')
   if phase=='same_cas_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0] and bsha==bp.index.roster_sha,'actual source-only ABA changed M/dir or roster')
  require(view.current() and cal.current()=='current','frozen actual pair calibration/source guard invalid')
  f=CarrierAdapter(w,theta());ib=BridgePublic(FactorPublic(f));iv=CompatibilityView(cap,cal,ib);require(iv.manifest_sha==view.manifest_sha,'independent current guard manifest mismatch');flat=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);d=Direct(f);receiver=PairPublic(iv);rows=[];prior={};path_cache={}
  for row,roster in requests(w,phase):
   path=path_cue(w,row['pair']) if roster=='pair' else triple_path(w);cue=TransferCue(path,w['s1'],row['measurement']);qid=(row['i'],roster);psha=sha256(path.wire()).hexdigest();stamp=(a.state,bp.index.manifest_sha,ib.index.manifest_sha,psha);cache_hit=stamp in path_cache
   if not cache_hit:
    g,gn=prof(lambda:graph_bridge(a,bp.index,path));fg,fgn=prof(lambda:graph_bridge(f,ib.index,path,flat,d.route));path_cache[stamp]=(g,fg,gn,fgn)
   g,fg,gn,fgn=path_cache[stamp];require(a.state==stamp[0] and view.current() and iv.current(),'stale phase-scoped actual path cache')
   prep,pn=prof(lambda:prepare_transfer(bp,cue,g));cf,cfns=prof(lambda:prepare_transfer(ib,cue,fg));require(prep['status']==cf['status'] and prep['path']==cf['path'] and prep['keys']==cf['keys'],'independent complete packed current path proof mismatch')
   results,pg,timing=compute(cal,view,prep);fr,fpg,ft=compute(cal,iv,cf);require(results==fr and pg==fpg,'independent same-Θ exact packed pairwise guard/query mismatch')
   wire,wn=prof(lambda:pair_frame(view,cue,prep,results['global_unguarded'],results['paired_primary']));rv,rn=prof(lambda:receiver.solve(cue));require(wire==rv,'independent uncached current public pairwise proof mismatch');prior[qid]=(wire,cue)
   evals={arm:evaluate(r,w,row) for arm,r in results.items()};relevant=t in row['pair'] or roster=='triple';drifted=row['i'] in w['drift_measurements'] and phase in ('swap_drift','uniform_drift','coherent_wrong_input');adversarial=row['adversarial'] or (phase=='coherent_wrong_input' and drifted)
   if phase=='initial':initial[qid]=dict(results=semantic(results),path_result=prep.get('path_result'),guard=pg['compatible'])
   else:
    if not relevant:require(semantic(results)==initial[qid]['results'] and prep.get('path_result')==initial[qid]['path_result'],'unrelated actual pairwise source changed')
    if phase in ('restore_moderate','restore_sparse','restore_swap','restore_uniform','restore_input','reacquire_bridge','same_cas_aba'):require(semantic(results)==initial[qid]['results'] and prep.get('path_result')==initial[qid]['path_result'],'restored actual source changed pairwise result')
   if prep['status']=='current':
    for arm,r in results.items():
     if r['preferred'] is not None:require(r['preferred'] in prep['keys'],'inferred bridge not in exact current candidate set')
    if not pg['compatible']:require(results['paired_primary']['preferred'] is None and results['paired_guard_global']['preferred'] is None and results['paired_primary']['pairs']==results['pairquery_unguarded']['pairs'],'pair guard dropped rival or accepted unqualified exemplar')
   if phase=='weak_bridge' and relevant:require(results['paired_primary']['preferred'] is None,'unqualified actual bridge got pairwise preference')
   compact={arm:{k:v for k,v in r.items() if k!='pair_guard'} for arm,r in results.items()}
   rows.append(dict(i=row['i'],roster=roster,variant=row['variant'],pair=row['pair'],expected_type=row['expected'],adversarial=adversarial,drifted=drifted,relevant=relevant,source_status=prep['status'],path_result=prep.get('path_result'),actual_bridge_keys=prep['keys'],results=compact,pair_guard=pg,eval=evals,frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),path_cache_hit=cache_hit,factor_graph_ns=0 if cache_hit else gn,packed_graph_ns=0 if cache_hit else fgn,path_prep_ns=pn,packed_prep_ns=cfns,score_ns=timing,wire_ns=wn,receiver_uncached_ns=rn))
   if (phase=='initial' and row['i'] in (0,2,7,9) and roster=='triple') or (phase in ('moderate_sparse','stable_sparse','swap_drift','uniform_drift','same_cas_aba') and relevant and row['expected']==t and row['variant']=='partial' and roster=='triple'):Path(f'example-{seed}-{phase}-{row["i"]:02d}-{roster}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.m,a.records,bp.index.records,view.entries));require(refs==({'raw':1,'compact':0} if w['mode']=='raw' else {'raw':0,'compact':1}),'duplicate numeric M in pairwise source')
  p=dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,bridge_roster_sha=bp.index.roster_sha,guard_manifest_sha=view.manifest_sha,guard_records=tuple(e.wire() for e in view.entries.values()),fit_policy_sha=cap.policy_sha,pair_cal_policy_sha=cal.policy_sha,delta=delta,source_commit_ns=commit_ns,local_sync_ns=sync_ns,guard_rebind_ns=rebind_ns,stale_rebind_required=stale,actual_path_cache_entries=len(path_cache),numeric_authority_refs=refs,rows=rows);out.append(p)
  cnt={arm:(sum(r['eval'][arm]['correct'] for r in rows if not r['adversarial']),sum(r['eval'][arm]['false'] for r in rows if not r['adversarial'])) for arm in ARMS34};print('phase',seed,phase,len(rows),cnt,flush=True)
  Path(f'world-{seed}.json').write_text(json.dumps(dict(seed=seed,mode=w['mode'],drift_type=t,rival_type=w['rival_type'],carrier_ns=carrier_ns,factor_boot_ns=boot_ns,bridge_boot_ns=bns,guard_boot_ns=vns,phases=out),indent=1,sort_keys=True))
 return w,public,TransferCue(path_cue(w,w['panel'][0]['pair']),w['s1'],w['panel'][0]['measurement'])
def main():
 (cap,fe),t=prof(fresh_fit);Path('theta_pairwise.json').write_text(json.dumps(dict(policy_sha=cap.policy_sha,fit_total_ns=t,policy=cap.policy),indent=1,sort_keys=True))
 for v in fe:Path(f'pair-source-{v["seed"]}.json').write_text(json.dumps(v,indent=1,sort_keys=True))
 (cal,ce),ct=prof(lambda:fresh_pair_cal(cap));Path('pair-cal-policy.json').write_text(json.dumps(dict(policy_sha=cal.policy_sha,fit_policy_sha=cap.policy_sha,cal_total_ns=ct,policy=cal.policy),indent=1,sort_keys=True))
 for v in ce:Path(f'pair-cal-source-{v["seed"]}.json').write_text(json.dumps(v,indent=1,sort_keys=True))
 print('fresh fit',cap.policy_sha,'pair calibration',cal.policy_sha,cal.policy['pair_table']['sparse'],flush=True)
 last=None
 for seed in HELD34:last=run(cap,cal,seed)
 w,p,cue=last;old=p.solve(cue);s=cap.supports[0];sid=s.refs[0].source_ids[0];pin=s.body.owner._active[sid][0]
 from experiments.knowledge_core_unification.hkb.body import _receipt
 change=s.body.write((Revoke(_receipt(pin)),));require(change.status=='source_and_memory_current','actual pair fit support revoke');require(cap.current()=='support_invalidated' and not p.verify(old,cue),'actual revoked fit source proof accepted');r=json.loads(p.solve(cue));require(r['result']['preferred'] is None,'retired fit source gave pairwise preference')
 Path('pair-support-revoke.json').write_text(json.dumps(dict(source_id=sid,state=s.body._state(),refusal=r,fit_policy=cap.policy_sha,pair_cal_policy=cal.policy_sha),indent=1));print('actual fresh fit support revoke retired pair access',flush=True)
if __name__=='__main__':main()
