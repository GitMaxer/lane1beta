"""Fresh source acquisition benchmark. Planner never sees evaluator labels or missing values."""
import json,time,statistics as st
from pathlib import Path
from hashlib import sha256
import numpy as np
from bench29 import theta,prof,reachable_numeric
from source35 import *
from cover35 import choose,requirements,structural
from pair34 import fresh_fit,fresh_pair_cal,pair_guard,pair_query,pair_frame,PairPublic,apply_guard
from guard33 import CompatibilityView
from transfer32 import TransferCue,prepare_transfer,model_result
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic,graph_bridge,Direct
from benchpair34 import evaluate
from experiments.knowledge_core_unification.hkb.contract import Observation
ARMS=('none','exact','greedy','static','random','available');GUARD_BUDGET=6;QUERY_BUDGET=5
class Run:
 def __init__(self,w,observer,cap,cal):
  self.w=w;self.obs=observer;self.cap=cap;self.cal=cal;self.a=CarrierAdapter(w,theta());self.bp=BridgePublic(FactorPublic(self.a));self.view=CompatibilityView(cap,cal,self.bp);self.pub=PairPublic(self.view);self.commits=[];self.plans=[];self.models=cap.policy['models']['sparse'];self.original_roster=self.a.source_roster_sha
 def cue(self,row):return TransferCue(triple_path(self.w) if row['roster']=='triple' else path_cue(self.w,row['pair']),self.w['s1'],row['measurement'])
 def check(self,cue):
  t=time.perf_counter_ns();p=prepare_transfer(self.bp,cue);g=pair_guard(self.view,p);r=apply_guard(p,g,pair_query(self.cal,p,'sparse'));base=model_result(self.cap,p,'sparse');wire=pair_frame(self.view,cue,p,base,r);current_ns=time.perf_counter_ns()-t
  t=time.perf_counter_ns();f=CarrierAdapter(self.w,theta());ib=BridgePublic(FactorPublic(f));iv=CompatibilityView(self.cap,self.cal,ib);flat=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);d=Direct(f);fg=graph_bridge(f,ib.index,cue.path,flat,d.route);fp=prepare_transfer(ib,cue,fg);require(p['status']==fp['status'] and p['path']==fp['path'] and p['keys']==fp['keys'],'independent exact packed source proof mismatch');fr=apply_guard(fp,pair_guard(iv,fp),pair_query(self.cal,fp,'sparse'));require(r==fr,'independent same-Theta exact pair result mismatch');rv=PairPublic(iv).solve(cue);require(wire==rv,'independent uncached current receiver mismatch');receiver_ns=time.perf_counter_ns()-t
  self.a.current();require(self.a.source_roster_sha==self.original_roster,'unrelated factor roster changed');refs=reachable_numeric((self.a.body.gate,self.a.m,self.a.records,self.bp.index.records,self.view.entries));require(refs==({'raw':1,'compact':0} if self.w['mode']=='raw' else {'raw':0,'compact':1}),'duplicate numeric M in active fixture');return p,g,r,dict(frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),current_ns=current_ns,receiver_ns=receiver_ns,source_status=p['status'],path_result=p.get('path_result'),state=self.a.state,numeric_refs=refs),wire
 def plan(self,event,types,budget,method,seed):
  offer=self.obs.offer(event);req=requirements(self.models,types);result=choose(offer.observed,req,offer.available,budget,method,seed);self.plans.append(dict(event=event,types=types,owner=offer.owner,state=offer.state,fingerprint=offer.fingerprint,observed=(offer.observed.before,offer.observed.after),**result));return offer,result
 def commit(self,offer,plan,cue,oldwire):
  actions=plan['actions']
  if not actions:return None
  old=self.a.state;before=dict((r.source,r) for _,r in live(self.w,offer.event));oldn=len(self.w['body'].owner._journal);reqbudget=2*N if plan['method']=='available' else plan['budget'];(ops,evidence),provider_ns=prof(lambda:self.obs.request(offer,actions,reqbudget));require(len(ops)==2 and len(before)==2,'two actual witness source revisions');change,commit_ns=prof(lambda:self.w['body'].write(ops));require(change.status=='source_and_memory_current' and len(self.w['body'].owner._journal)==oldn+2,'actual observation commit mismatch');require(json.loads(self.pub.solve(cue))['result']['status']=='explicit_rebind_required' and not self.pub.verify(oldwire,cue),'old source epoch proof accepted');n=len(self.w['body'].owner._journal);delta,sync_ns=prof(self.bp.sync_after_external);require(delta['status']=='current' and not delta['source_replayed'] and len(self.w['body'].owner._journal)==n,'source acquisition replay');require(json.loads(self.pub.solve(cue))['result']['status']=='explicit_rebind_required','guard silently readmitted');rebind,rebind_ns=prof(self.view.rebind);require(rebind['status']=='current' and not rebind['source_replayed'] and len(self.w['body'].owner._journal)==n,'guard replay');pair,status=read_pair(self.w['body'],offer.keys);require(status=='observed' and from_pair(pair)==offer.observed.add(actions),'actual source receipt facets differ from selected actions');after=dict((r.source,r) for _,r in live(self.w,offer.event));require(before.keys()==after.keys(),'source identity replaced instead of CAS revision')
  for sid,x in before.items():
   y=after[sid];require(y.revision==x.revision+1 and y.group==x.group and y.event==x.event,'witness revision/lineage mismatch')
   for oldrows,newrows in ((x.before,y.before),(x.after,y.after),(x.before_levels,y.before_levels),(x.after_levels,y.after_levels)):
    require(all(i in dict(newrows) and dict(newrows)[i]==z for i,z in oldrows),'pre-existing raw measured facet altered')
  rec=dict(event=offer.event,change=evidence,new_state=self.a.state,source_fingerprint=pair.ref.fingerprint,new_source_ids=pair.ref.source_ids,old_state=old,source_write_count=2,provider_ns=provider_ns,commit_ns=commit_ns,local_sync_ns=sync_ns,guard_rebind_ns=rebind_ns,delta=delta,actual_pair=pair.wire());self.commits.append(rec);return rec

def run(seed,method,cap,cal):
 (w,obs),body_ns=prof(lambda:build(seed));rr,boot_ns=prof(lambda:Run(w,obs,cap,cal));rows=[];initial_fingerprints={}
 # Complete triple source roster determines all guard competitors, not any intended route.
 anchor=w['panel'][2];cue=rr.cue(anchor);p,g,r,pre,oldwire=rr.check(cue);require(p['status']=='current' and len(p['types'])==3 and p['path_result']['count']==3,'actual guard roster not complete triple');remaining=GUARD_BUDGET
 for t in p['types']:
  event=f'bridge-exemplar-{t}';offer,plan=rr.plan(event,p['types'],remaining,method,seed+100+t)
  if plan['actions']:
   rr.commit(offer,plan,cue,oldwire);remaining-=len(plan['actions']);p,g,r,post,oldwire=rr.check(cue);require(p['path_result']==pre['path_result'],'source path ambiguity changed by measured facets')
  else:post=pre if not rr.commits else post
 guard_plans=tuple(rr.plans);guard_commits=tuple(rr.commits);guard=dict(initial=pre,final=post,plans=guard_plans,commits=guard_commits,measured=sum(len(x['actions']) for x in guard_plans),compatible=g['compatible'])
 for row in w['panel']:
  cue=rr.cue(row);p,g,r,pre,oldwire=rr.check(cue);early=evaluate(r,w,row);plan=None;rec=None;final=pre;after=r
  if p['status']=='current' and g['compatible']:
   offer,plan=rr.plan(row['event'],p['types'],QUERY_BUDGET,method,seed+1000+row['i']);
   if plan['actions']:
    rec=rr.commit(offer,plan,cue,oldwire);q,g2,after,final,wire=rr.check(cue);require(q['status']==p['status'] and q['keys']==p['keys'] and q['path_result']==p['path_result'] and g2['compatible'],'source guard/path changed by query measurement acquisition');
  elif p['status']!='current':require(r['preferred'] is None,'unqualified actual source got preference')
  ev=evaluate(after,w,row);res=dict(i=row['i'],variant=row['variant'],roster=row['roster'],expected_type=row['expected'],adversarial=row['adversarial'],initial=early,final=ev,initial_status=r['status'],result=after,guard_compatible=g['compatible'],plan=plan,commit=rec,initial_proof=pre,final_proof=final);rows.append(res)
  if method=='exact' and rec is not None and row['i'] in (0,2,3):Path(f'example-{seed}-{row["i"]}.json').write_bytes(wire+b'\n')
 out=dict(seed=seed,mode=w['mode'],availability=w['availability_mode'],method=method,body_ns=body_ns,boot_ns=boot_ns,guard=guard,rows=rows,commits=len(rr.commits),actual_source_writes=sum(x['source_write_count'] for x in rr.commits),factor_roster_unchanged=rr.a.source_roster_sha==rr.original_roster);print('held',seed,method,'guard facets',guard['measured'],'compatible',guard['compatible'],'query facets',sum(len(r['plan']['actions']) for r in rows if r['plan']),'strict',sum(r['final']['correct'] for r in rows if not r['adversarial']),sum(r['final']['false'] for r in rows if not r['adversarial']),'commits',out['commits'],flush=True)
 Path(f'world-{seed}-{method}.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out

def main():
 (cap,fe),fit_ns=prof(fresh_fit);(cal,ce),cal_ns=prof(lambda:fresh_pair_cal(cap));require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen actual W34 fit/cal replay changed');Path('frozen-replay.json').write_text(json.dumps(dict(fit=cap.policy_sha,cal=cal.policy_sha,fit_ns=fit_ns,cal_ns=cal_ns),indent=1));print('frozen',cap.policy_sha,cal.policy_sha,flush=True)
 for seed in WORLDS:
  for method in ARMS:run(seed,method,cap,cal)
if __name__=='__main__':main()
