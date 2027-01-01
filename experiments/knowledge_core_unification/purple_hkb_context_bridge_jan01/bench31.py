import os,sys,json,time,statistics,tracemalloc
from pathlib import Path
from hashlib import sha256
from bench29 import theta,reachable_numeric,prof,memory
from source31 import *
from path31 import *
from carrier29 import CarrierAdapter
from public29 import Flat
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
PHASE_FOCUS={
'duplicate_witness':('switch01','context_mix','switch12','distant'),
'revoke_extra_witness':('switch01','context_mix','switch12','distant'),
'acquire_alias_bridge':('switch01','alias_wrong_object','wrong_object','distant'),
'revoke_alias_bridge':('switch01','alias_wrong_object','wrong_object','distant'),
'acquire_reverse':('switch01','reverse10','context_mix','switch12','distant'),
'revoke_reverse':('switch01','reverse10','context_mix','switch12','distant'),
'duplicate01':('switch01','context_mix','two_switches012','switch12','distant'),
'weak01':('switch01','context_mix','two_switches012','switch12','distant'),
'revoke_weak':('switch01','context_mix','two_switches012','switch12','distant'),
'revoke_duplicate':('switch01','context_mix','two_switches012','switch12','distant'),
'conflict01':('switch01','shortcut02','context_mix','switch12','distant'),
'revoke_conflict':('switch01','shortcut02','context_mix','switch12','distant'),
'revoke_primary':('switch01','two_switches012','shortcut02','switch12','distant'),
'reacquire_primary':('switch01','two_switches012','shortcut02','switch12','distant'),
'revision_to02':('switch01','shortcut02','two_switches012','switch12','distant'),
'restore01':('switch01','shortcut02','two_switches012','switch12','distant'),
'same_cas_bridge_aba':KINDS}
def expectation(w,phase,kind):
 if kind=='distant':return w['ys'][-1]
 if kind=='alias_wrong_object':return w['ys'][-1] if phase=='acquire_alias_bridge' else None
 if kind=='reverse10':return w['xs'][-1] if phase=='acquire_reverse' else None
 if kind=='shortcut02':return w['xs'][-1] if phase=='revision_to02' else None
 if kind in ('clean','switch12','continuity_mix'):return w['xs'][-1]
 if kind in ('switch01','two_switches012','noisy_switch','partial_switch'):
  return None if phase in ('duplicate01','weak01','revoke_weak','conflict01','revoke_primary','revision_to02') else w['xs'][-1]
 return None
def eval_result(r,expect):return bool(r['status']=='candidate_only' and r['endpoint']==expect and expect is not None),bool(r['status']=='candidate_only' and (expect is None or r['endpoint']!=expect))
def peak(fn):
 tracemalloc.start();v=fn();_,p=tracemalloc.get_traced_memory();tracemalloc.stop();return v,p
def source_sem(g):
 def row(v):
  read=v['read'];return dict(record=v['record'],proof=v['proof'],target=v['target'],descriptor=v.get('destination_descriptor'),factual=read['factual'] if read else None,geometry_proof=read['geometry']['proof'] if read else None)
 return sha(tuple((k,row(v)) for k,v in sorted(g['evidence'].items())))
def run(seed,mode):
 t=theta();w,carrier_ns=prof(lambda:build(seed,mode));a,boot_ns=prof(lambda:CarrierAdapter(w,t));bp,bboot=prof(lambda:BridgePublic(FactorPublic(a)));q={k:PathCue(v) for k,v in panel(w).items()};out=[];prior={};stable_distant=None;stable12=None;stable_bridge12=None
 print('boot',seed,mode,a.shape,bp.index.memory(),flush=True)
 def it():yield 'initial',();yield from mutations(w)
 for phase,ops in it():
  delta=None;commit_ns=None;up_ns=None
  if ops:
   old=a.state;bsha=bp.index.roster_sha;before=len(w['body'].owner._journal);change,commit_ns=prof(lambda:w['body'].write(ops));after=len(w['body'].owner._journal);require(change.status=='source_and_memory_current','actual source bridge commit pending/unavailable')
   if prior:require(all(not bp.verify(p,q[k]) for k,p in prior.items()),'stale bridge path accepted')
   delta,up_ns=prof(bp.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(w['body'].owner._journal)==after,'actual source bridge replayed');require(bp.sync_after_external()['status']=='already_current','idempotent bridge follow')
   if phase=='same_cas_bridge_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0] and bsha==bp.index.roster_sha,'actual bridge ABA changed M/dir or active roster')
  full,full_ns=prof(lambda:CarrierAdapter(w,t));independent,iboot=prof(lambda:BridgeIndex(full));require(a.manifest_sha==full.manifest_sha and bp.index.manifest_sha==independent.manifest_sha,'independent current bridge/factor roster mismatch')
  packed,flatboot=prof(lambda:(full.A[:,None,:]*full.O[None,:,:]).reshape(-1,full.access_width).astype(np.int8));direct=Direct(full);follower=BridgePublic(FactorPublic(full));require(follower.index.manifest_sha==independent.manifest_sha,'independent live bridge receiver current roster')
  rows=[];selected=KINDS if phase=='initial' else PHASE_FOCUS[phase];prior={}
  for k in selected:
   qq=q[k];g,gn=prof(lambda:graph_bridge(a,bp.index,qq));rr,dpn=prof(lambda:dp_strict(g));r,stats=rr;wire,wn=prof(lambda:frame_bridge(a,bp.index,qq,g,r));ex,en=prof(lambda:enum_strict(g));require(r==ex[0],'exact bridge DP vs enumeration discrepancy')
   fg,fgn=prof(lambda:graph_bridge(full,independent,qq,packed,direct.route));exf,fen=prof(lambda:enum_strict(fg));fw,fwn=prof(lambda:frame_bridge(full,independent,qq,fg,exf[0]));require(fw==wire,'independent packed full exact bridge source proof mismatch')
   fr,repn=prof(lambda:follower.solve(qq));require(fr==wire,'independent current bridge public verifier mismatch')
   # Strong same-context and deliberately invalid identity-only controls on same input.
   sg,sgn=prof(lambda:graph_strict(a,qq));sr=dp_strict(sg)[0];lg,lgn=prof(lambda:graph_naive_control(a,bp.index,qq));lr=dp_strict(lg)[0];expect=expectation(w,phase,k);ok,false=eval_result(r,expect);sok,sfalse=eval_result(sr,expect);lok,lfalse=eval_result(lr,expect);require(not false,'false bridge public path')
   if phase=='initial' and k=='context_mix':require((r['status'],r['count'],sr['count'],lr['count'])==('ambiguous_paths',3,2,2**w['depth']),'wrong context bridge multiplicity')
   if phase=='initial' and k=='role_mix':require(r['count']==2**w['depth'] and r['status']=='ambiguous_paths','lost same-context role paths')
   if k=='switch01':
    if phase=='duplicate_witness':require(r['status']=='candidate_only' and r['count']==1,'counted witness as bridge branch')
    if phase in ('duplicate01','revoke_weak'):require(r['status']=='ambiguous_paths' and r['count']==2,'lost parallel qualified bridge branch')
    if phase=='weak01':require(r['status']=='unresolved_refusal' and r['count']==2 and any(x[2]=='unqualified_bridge' for x in g['unresolved']),'weak bridge contender dropped')
    if phase=='conflict01':require(r['status']=='unresolved_refusal' and any(x[2]=='unqualified_bridge' for x in g['unresolved']),'conflict bridge contender dropped')
   if k=='switch12':
    require(ok,'unrelated actual bridge lost');sem=source_sem(g);stable12=stable12 or sem;require(sem==stable12,'unrelated actual switch12 edge proof changed');bk=bridge_key(w['tag'],w['xs'][w['s2']],BRIDGE[0],w['axes'][0][1]);br=g['bridge_evidence'][bk];bs=sha((br['record'],br['read']['factual'],br['read']['geometry']['proof']));stable_bridge12=stable_bridge12 or bs;require(bs==stable_bridge12,'unrelated actual bridge12 source proof changed')
   if k=='distant':require(ok,'unrelated actual path lost');sem=source_sem(g);stable_distant=stable_distant or sem;require(sem==stable_distant,'unrelated actual distant edge proof changed')
   trace=None
   if phase=='initial' and k in ('context_mix','switch01','role_mix'):
    _,p1=peak(lambda:graph_bridge(a,bp.index,qq));_,p2=peak(lambda:graph_bridge(full,independent,qq,packed,direct.route));_,p3=peak(lambda:dp_strict(g));_,p4=peak(lambda:enum_strict(g));trace=dict(factor_graph_B=p1,packed_flat_graph_B=p2,dp_B=p3,enumeration_B=p4)
   row=dict(kind=k,result=r,expected=expect,correct=ok,false=false,same_context=sr,same_context_correct=sok,same_context_false=sfalse,naive=lr,naive_correct=lok,naive_false=lfalse,frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),product_counts=tuple(c['possible'] for c in g['comp']),near_counts=tuple(len(c['near']) for c in g['comp']),source_reads=sum(v['read'] is not None for v in g['evidence'].values()),bridge_reads=sum(v['read'] is not None for v in g['bridge_evidence'].values()),bridge_alternatives=len(g['bridge_evidence']),excluded=len(g['excluded']),unresolved_count=len(g['unresolved']),cycles=len(g['cycles']),dp=stats,enumeration=ex[1],factor_graph_ns=gn,dp_ns=dpn,wire_ns=wn,enum_ns=en,packed_flat_graph_ns=fgn,flat_enum_ns=fen,flat_wire_ns=fwn,receiver_ns=repn,same_context_graph_ns=sgn,naive_graph_ns=lgn,trace=trace)
   rows.append(row);prior[k]=wire
   if phase=='initial' and k in ('switch01','two_switches012','context_mix','reverse10','alias_wrong_object') or phase in ('duplicate01','weak01','conflict01','revoke_primary','revision_to02','same_cas_bridge_aba') and k=='switch01':Path(f'example-{seed}-{mode}-{phase}-{k}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.records,a.routes,a.slots,a.m,bp.index.records,bp.index.by_scope));require(refs==({'raw':1,'compact':0} if mode=='raw' else {'raw':0,'compact':1}),'duplicate actual raw M')
  p=dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,manifest_sha=a.manifest_sha,bridge_roster_sha=bp.index.roster_sha,bridge_manifest_sha=bp.index.manifest_sha,bridge_records=tuple(r.wire() for r in bp.index.records.values()),delta=delta,source_commit_ns=commit_ns,local_sync_ns=up_ns,full_factor_bootstrap_ns=full_ns,full_bridge_bootstrap_ns=iboot,packed_matrix_bootstrap_ns=flatboot,memory=dict(bp.index.memory(),bridge_metadata_heap_B=heap((bp.index.records,bp.index.by_scope,bp.index.manifest),set()),factor_matrix_B=a.A.nbytes+a.O.nbytes,packed_matrix_B=packed.nbytes,numeric_authority_refs=refs),rows=rows)
  out.append(p);print('phase',seed,mode,phase,'correct',sum(r['correct'] for r in rows),'naive_false',sum(r['naive_false'] for r in rows),'same',sum(r['same_context_correct'] for r in rows),'switch01',[r['result']['status']+':'+str(r['result']['count']) for r in rows if r['kind']=='switch01'],flush=True)
  Path(f'world-{seed}-{mode}.json').write_text(json.dumps(dict(seed=seed,mode=mode,carrier_ns=carrier_ns,factor_boot_ns=boot_ns,bridge_boot_ns=bboot,phases=out),indent=1,sort_keys=True))
 return out
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
