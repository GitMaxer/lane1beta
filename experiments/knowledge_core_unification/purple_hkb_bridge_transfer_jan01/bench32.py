import json,time,statistics,tracemalloc
from pathlib import Path
from hashlib import sha256
from bench29 import theta,prof,reachable_numeric
from source32 import *
from transfer32 import *
from pairs32 import read_pair
from model32 import ARMS,LEARNED
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic,BridgeIndex,graph_bridge,dp_strict,Direct
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
def evaluate(result,w,row):
 expected=w['bridge_pairs'][row['expected']][0] if row['expected'] is not None else None;prefer=result.get('preferred');ok=result['status']=='proposal_only' and prefer==expected and expected is not None;false=result['status']=='proposal_only' and not ok
 return bool(ok),bool(false),expected
def selection(w,phase):
 if phase=='initial':return w['panel']
 panel=w['panel'];i0=panel[0];r1=next(r for r in panel if r['pair']==(0,1) and r['expected']==1 and r['variant']=='clean');r2=next(r for r in panel if r['pair']==(1,2) and r['expected']==2 and r['variant']=='clean');p0=next(r for r in panel if r['pair']==(0,2) and r['expected']==0 and r['variant']=='partial')
 return (i0,r1,r2,p0)
def forbidden(phase,row):
 return (phase=='revoke_bridge0' and 0 in row['pair']) or (phase=='weak_competitor0' and bool(set(row['pair'])&{0,1})) or phase=='revoke_measurement' and row['i']==0
def run_held(cap,seed):
 w,carrier_ns=prof(lambda:build_held(seed));a,boot_ns=prof(lambda:CarrierAdapter(w,theta()));bp,bns=prof(lambda:BridgePublic(FactorPublic(a)));public=TransferPublic(cap,bp);out=[];prior={};initial={}
 print('held',seed,w['mode'],a.shape,bp.index.memory(),flush=True)
 def it():yield 'initial',();yield from mutations(w)
 for phase,ops in it():
  delta=None;commit_ns=sync_ns=None
  if ops:
   old=a.state;change,commit_ns=prof(lambda:w['body'].write(ops));require(change.status=='source_and_memory_current','actual held source commit failed')
   if prior:
    qid=next(iter(prior));oldwire,q=prior[qid];require(not public.verify(oldwire,q),'stale transfer proof accepted')
   before=len(w['body'].owner._journal);delta,sync_ns=prof(bp.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(w['body'].owner._journal)==before,'actual external transfer source replay')
   if phase=='same_cas_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0],'source-only transfer ABA changed M/dir')
  require(cap.current()=='current','frozen fit/cal source capability unexpectedly invalid');f=CarrierAdapter(w,theta());ib=BridgePublic(FactorPublic(f));flat=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);d=Direct(f);receiver=TransferPublic(cap,ib);rows=[];prior={}
  for row in selection(w,phase):
   cue=TransferCue(path_cue(w,row['pair']),w['s1'],row['measurement']);prep,pn=prof(lambda:prepare_transfer(bp,cue));results={};timing={}
   for arm in ARMS:
    r,t=prof(lambda:model_result(cap,prep,arm));results[arm]=r;timing[arm]=t
   gflat,fgn=prof(lambda:graph_bridge(f,ib.index,cue.path,flat,d.route));cf,cfns=prof(lambda:prepare_transfer(ib,cue,gflat));require(prep['status']==cf['status'] and prep['path']==cf['path'] and prep['keys']==cf['keys'],'independent full packed graph/preparation mismatch')
   for arm in ARMS:require(results[arm]==model_result(cap,cf,arm),'exact flat same frozen Θ residual or candidate mismatch')
   wire,wn=prof(lambda:make_frame(cap,bp,cue,prep,results['sparse'],'sparse'));rv,rn=prof(lambda:receiver.solve(cue));require(wire==rv,'independent current public transfer proof mismatch');prior[row['i']]=(wire,cue)
   evals={}
   for arm,r in results.items():
    ok,false,expected=evaluate(r,w,row);evals[arm]=dict(correct=ok,false=false,expected=expected)
    if forbidden(phase,row):require(r['preferred'] is None,'unqualified path/measurement got transfer proposal')
   if phase=='initial':
    require(prep['status']=='current' and prep['path_result']['status']=='ambiguous_paths' and prep['path_result']['count']==2 and len(prep['keys'])==2,'held expected exact two current source bridge alternatives');initial[row['i']]=dict(results=results,path_result=prep['path_result'])
   elif not forbidden(phase,row):
    require(results==initial[row['i']]['results'] and prep['path_result']==initial[row['i']]['path_result'],'unchanged current source bridge/measurement changed frozen access result')
   # All matched paths and all rivals preserved, including when a proposal is preferred.
   trace=None
   if phase=='initial' and row['i']==0:
    tracemalloc.start();model_result(cap,prep,'sparse');_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();trace=dict(sparse_kernel_peak_B=peak)
   rows.append(dict(i=row['i'],variant=row['variant'],pair=row['pair'],expected_type=row['expected'],adversarial=row['adversarial'],path_result=prep.get('path_result'),source_status=prep['status'],bridge_keys=prep['keys'],results=results,eval=evals,frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),path_prep_ns=pn,packed_graph_ns=fgn,packed_prep_ns=cfns,score_ns=timing,wire_ns=wn,receiver_ns=rn,trace=trace))
   if phase=='initial' and row['i'] in (0,2,6,7,8,9,10) or row['i']==0 and phase in ('revoke_bridge0','weak_competitor0','revoke_measurement','same_cas_aba'):Path(f'example-{seed}-{phase}-{row["i"]:02d}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.m,a.records,bp.index.records));require(refs==({'raw':1,'compact':0} if w['mode']=='raw' else {'raw':0,'compact':1}),'duplicate numeric M in transfer source')
  p=dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,bridge_roster_sha=bp.index.roster_sha,policy_sha=cap.policy_sha,delta=delta,source_commit_ns=commit_ns,local_sync_ns=sync_ns,numeric_authority_refs=refs,factor_matrix_B=a.A.nbytes+a.O.nbytes,packed_matrix_B=flat.nbytes,rows=rows)
  out.append(p);cnt={arm:(sum(r['eval'][arm]['correct'] for r in rows if not r['adversarial']),sum(r['eval'][arm]['false'] for r in rows if not r['adversarial'])) for arm in ARMS};print('phase',seed,phase,cnt,flush=True)
  Path(f'world-{seed}.json').write_text(json.dumps(dict(seed=seed,mode=w['mode'],carrier_ns=carrier_ns,factor_boot_ns=boot_ns,bridge_boot_ns=bns,phases=out),indent=1,sort_keys=True))
 return w,public,TransferCue(path_cue(w,w['panel'][0]['pair']),w['s1'],w['panel'][0]['measurement'])
def fit_lifecycle(cap,public,cue):
 s=cap.supports[0];body=s.body;first=s.refs[0];pair,status=read_pair(body,first.keys);require(status=='observed','actual fit support current');kf,kr=first.keys;before=body._state();old=public.solve(cue);oldres=json.loads(old)['result'];sha0=cap.policy_sha
 # Unrelated source-only ABA actual temporary receipt (replica no numeric M).
 rep=KnowledgeBody.loads(body.owner.dumps());ops=tuple(Write(packet('unrelated-fit-aba',f'fit-aba-{g}',kf[5],kf[3],kr[5],pair.before,pair.after,(kf[0]+'-outside',kf[1],1)),None) for g in (0,1));pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 change=body.write(ops+tuple(Revoke(x) for x in pins));require(change.status=='source_and_memory_current','fit unrelated source commit');after=body._state();require(before[1:]==after[1:] and before[0]<after[0],'fit source-only ABA changed M/dir');result,check_ns=prof(cap.current);require(result=='current' and cap.policy_sha==sha0 and json.loads(public.solve(cue))['result']==oldres and not public.verify(old,cue),'unrelated fit support rebind failed')
 # Actual source witness revoke invalidates learned policy even if other worlds still support type.
 prior=public.solve(cue);sid=first.source_ids[0];pin=body.owner._active[sid][0];change=body.write((Revoke(_receipt(pin)),));require(change.status=='source_and_memory_current','actual fit support revoke');require(cap.current()=='support_invalidated' and cap.policy_sha==sha0,'withdrawn actual support not invalidated');res=json.loads(public.solve(cue));require(res['result']['status']=='support_invalidated' and res['result']['preferred'] is None and not public.verify(prior,cue),'revoked support proposed transfer')
 out=dict(unrelated_before=before,unrelated_after=after,unrelated_support_recheck_ns=check_ns,unrelated_same_prediction=True,old_proof_rejected=True,fit_revoke_source_id=sid,fit_revoke_state=body._state(),revoked_refusal=res,policy_sha=sha0)
 Path('fit-lifecycle.json').write_text(json.dumps(out,indent=1));print('fit support lifecycle current rebound then sticky invalidated',flush=True)
def main():
 fit,fit_ns=prof(fit_policy);cap,evidence=fit;Path('theta_bridge.json').write_text(json.dumps(dict(policy_sha=cap.policy_sha,fit_total_ns=fit_ns,policy=cap.policy),indent=1,sort_keys=True))
 for w in evidence:Path(f'pair-source-{w["seed"]}.json').write_text(json.dumps(w,indent=1,sort_keys=True))
 print('fit policy',cap.policy_sha,cap.policy['fit_examples'],cap.policy['cal_examples'],cap.policy['calibration'],flush=True)
 last=None
 for seed in HELD:last=run_held(cap,seed)
 fit_lifecycle(cap,last[1],last[2])
if __name__=='__main__':main()
