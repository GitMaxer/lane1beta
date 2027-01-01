import os,sys,json,time,statistics,tracemalloc
from pathlib import Path
from hashlib import sha256
from bench29 import theta,reachable_numeric,prof,memory
from source30strict import *
from deep30strict import *
from carrier29 import CarrierAdapter
from public29 import Flat
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
PHASE_FOCUS={
'revoke_endpoint_descriptor':('clean','continuity_mix','context_mix','role_mix','distant'),
'reacquire_endpoint_descriptor':('clean','continuity_mix','context_mix','role_mix','distant'),
'revision':('clean','continuity_mix','context_mix','distant'),
'undo':('clean','continuity_mix','context_mix','distant'),
'cycle':('clean','continuity_mix','context_mix','distant'),
'restore_cycle':('clean','continuity_mix','context_mix','distant'),
'weak':('clean','continuity_mix','context_mix','distant'),
'revoke_weak':('clean','continuity_mix','context_mix','distant'),
'revoke_context':('clean','continuity_mix','context_mix','distant'),
'reacquire_context':('clean','continuity_mix','context_mix','distant'),
'same_cas_aba':KINDS}
def expectation(w,phase,kind):
 if kind=='distant':return w['ys'][-1]
 if kind not in ('clean','continuity_mix','partial','noisy'):return None
 if phase=='revision':return w['ys'][-1] if kind=='continuity_mix' else None
 if phase in ('cycle','weak','revoke_endpoint_descriptor'):return None
 return w['xs'][-1]
def separated(p,q):
 path=[];prev=None
 for c in q.cues:
  f=p.propose_factor(c)
  if f.status!='candidate_only':return dict(status=f.status,endpoint=None,completed=len(path))
  if prev is not None and f.candidate[2]!=prev:return dict(status='incompatible_continuity',endpoint=None,completed=len(path))
  prev=f.source_read['factual']['identity'];path.append(f.candidate)
 return dict(status='candidate_only',endpoint=prev,completed=len(path))
def peak(fn):
 tracemalloc.start();obj=fn();cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return obj,peak
def frame_hash(x):return sha256(x).hexdigest()
def run(seed,mode):
 t=theta();w,carrier_ns=prof(lambda:build(seed,mode));a,boot_ns=prof(lambda:CarrierAdapter(w,t));public=FactorPublic(a);pipeline=StrictPathPublic(public);q={k:PathCue(v) for k,v in panel(w).items()};out=[];prior={}
 print('boot',seed,mode,a.shape,flush=True)
 def it():yield 'initial',();yield from mutations(w)
 for phase,ops in it():
  delta=None;commit_ns=None;up_ns=None
  if ops:
   old=a.state;before=len(w['body'].owner._journal);change,commit_ns=prof(lambda:w['body'].write(ops));after=len(w['body'].owner._journal);require(change.status=='source_and_memory_current','actual source commit pending/unavailable')
   if prior:
    require(all(not pipeline.verify(p,q[k]) for k,p in prior.items()),'stale factor path accepted')
   delta,up_ns=prof(public.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(w['body'].owner._journal)==after,'actual single CAS replayed');require(public.sync_after_external()['status']=='already_current','idempotent current factor follows')
   if phase=='same_cas_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0],'actual source-only ABA changed numeric carrier')
  full,full_ns=prof(lambda:CarrierAdapter(w,t));require(a.manifest_sha==full.manifest_sha and a.source_roster_sha==full.source_roster_sha,'independent complete current factor roster')
  flat,flatboot=prof(lambda:Flat(full));direct=Direct(full);follower=StrictPathPublic(FactorPublic(full));rows=[];selected=KINDS if phase=='initial' else PHASE_FOCUS[phase];prior={}
  for k in selected:
   qq=q[k];g,gn=prof(lambda:graph_strict(a,qq));rr,dpn=prof(lambda:dp_strict(g));r,stats=rr;wire,wn=prof(lambda:frame_strict(a,qq,g,r));ex,en=prof(lambda:enum_strict(g));require(r==ex[0],'exact DP vs enumeration discrepancy')
   fg,fgn=prof(lambda:graph_strict(full,qq,flat.full,direct.route));exf,fen=prof(lambda:enum_strict(fg));fw,fwn=prof(lambda:frame_strict(full,qq,fg,exf[0]));require(fw==wire,'independent flat exact source path proof mismatch')
   fr,repn=prof(lambda:follower.solve(qq));require(fr==wire,'independent current public path verifier mismatch')
   sep,sepn=prof(lambda:separated(public,qq));expect=expectation(w,phase,k);ok=(r['status']=='candidate_only' and r['endpoint']==expect and expect is not None);false=(r['status']=='candidate_only' and not ok);semp=(sep['status']=='candidate_only' and sep['endpoint']==expect and expect is not None);false_sep=(sep['status']=='candidate_only' and not semp);require(not false,'false strict public path candidate')
   loose=None
   if phase=='initial' and k in ('context_mix','switch_context','role_mix'):
    lg=graph(a,qq);loose=dp(lg)[0]
   if phase=='initial' and k=='context_mix':require(r['count']==2 and r['status']=='ambiguous_paths','lost distinct fixed-context paths')
   if phase=='initial' and k=='role_mix':require(r['count']==2**w['depth'] and r['status']=='ambiguous_paths','lost distinct same-context role paths')
   if phase=='initial' and k=='switch_context':require(r['status']=='unresolved_refusal','unattested context switch accepted')
   if phase=='revoke_endpoint_descriptor' and k=='clean':require(any(x[2]=='unqualified_destination_descriptor' for x in g['unresolved']),'unqualified terminal descriptor not caught')
   if phase=='initial' and k=='continuity_mix':require(r['status']=='candidate_only' and sep['status']!='candidate_only','failed conditional continuity diagnostic')
   if phase=='cycle' and k=='clean':require(r['status']=='cyclic_refusal','real source cycle lost')
   trace=None
   if phase in ('initial','weak') and k in ('context_mix','continuity_mix','role_mix'):
    _,p1=peak(lambda:graph_strict(a,qq));_,p2=peak(lambda:graph_strict(full,qq,flat.full,direct.route));_,p3=peak(lambda:dp_strict(g));_,p4=peak(lambda:enum_strict(g));trace=dict(factor_graph_B=p1,flat_graph_B=p2,dp_B=p3,enumeration_B=p4)
   row=dict(kind=k,result=r,loose_context_diagnostic=loose,expected=expect,correct=ok,false=false,separate=sep,separate_correct=semp,separate_false=false_sep,frame_sha=frame_hash(wire),frame_bytes=len(wire),product_counts=tuple(c['possible'] for c in g['comp']),near_counts=tuple(len(c['near']) for c in g['comp']),source_reads=sum(v['read'] is not None for v in g['evidence'].values()),unresolved_count=len(g['unresolved']),cycles=len(g['cycles']),dp=stats,enumeration=ex[1],all_source_proofs=len(g['evidence']),factor_graph_ns=gn,dp_ns=dpn,wire_ns=wn,enumeration_ns=en,flat_graph_ns=fgn,flat_enum_ns=fen,flat_wire_ns=fwn,receiver_ns=repn,separate_ns=sepn,trace=trace)
   rows.append(row);prior[k]=wire
   if phase=='initial' and k in ('continuity_mix','context_mix','role_mix','switch_context') or phase in ('weak','cycle','same_cas_aba','revoke_endpoint_descriptor') and k=='clean':
    Path(f'example-{seed}-{mode}-{phase}-{k}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.records,a.routes,a.slots,a.m));require(refs==({'raw':1,'compact':0} if mode=='raw' else {'raw':0,'compact':1}),'duplicate actual raw M')
  p=dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,manifest_sha=a.manifest_sha,delta=delta,source_commit_ns=commit_ns,local_sync_ns=up_ns,full_bootstrap_ns=full_ns,flat_matrix_bootstrap_ns=flatboot,memory=memory(a,flat),rows=rows)
  out.append(p);print('phase',seed,mode,phase,'correct',sum(r['correct'] for r in rows),'ambig',[r['result']['count'] for r in rows if r['kind']=='context_mix'],'separate',sum(r['separate_correct'] for r in rows),flush=True)
  Path(f'world-{seed}-{mode}.json').write_text(json.dumps(dict(seed=seed,mode=mode,carrier_ns=carrier_ns,bootstrap_ns=boot_ns,phases=out),indent=1,sort_keys=True))
 return out
if __name__=='__main__':
 seed=int(sys.argv[1]);mode=sys.argv[2];run(seed,mode)
