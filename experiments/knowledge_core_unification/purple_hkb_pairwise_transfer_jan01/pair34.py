"""Complete pair-specific observed support, no scalar average or source permission."""
from hashlib import sha256
import json
from factor import sha
from experiments.knowledge_core_unification.hkb.contract import encode,require
from sourcepair34 import FIT34,CAL34,PAIR_CAL34,build_pair_world,BRIDGE
from pairs32 import read_pair,Support
from model32 import ARMS,fit_models,calibrate,predictions,residuals,predict
from transfer32 import FitCapability,TransferCue,prepare_transfer,model_result,make_frame
from guard33 import GuardCal,CompatibilityView,guarded,pertype_result
VERSION='hkb.pairwise-observed-rival-transfer.v1'
def read_split(seeds,split):
 rows=[[] for _ in range(3)];supports=[];evidence=[]
 for seed in seeds:
  w=build_pair_world(seed,split);refs=[];records=[]
  for t,k in w['spec']:
   pair,status=read_pair(w['body'],k);require(status=='observed','unqualified actual pairwise fit/cal source');rows[t].append((pair.before,pair.after));refs.append(pair.ref);records.append(dict(type=t,keys=k,source_fingerprint=pair.ref.fingerprint,source_ids=pair.ref.source_ids,before_facets=len(pair.before.rows),after_facets=len(pair.after.rows)))
  s=Support(w['body'],tuple(refs));supports.append(s);evidence.append(dict(seed=seed,split=split,owner=w['body']._namespace(),state=w['body']._state(),source_proof_sha=s.sha,rows=records))
 return rows,supports,evidence
def fresh_fit():
 fit,fs,fe=read_split(FIT34,'fit');cal,cs,ce=read_split(CAL34,'cal');models=fit_models(fit);calibration=calibrate(models,cal);supports=fs+cs;policy=dict(version='hkb.theta-bridge34.v1',fit_worlds=FIT34,cal_worlds=CAL34,fit_examples=sum(map(len,fit)),cal_examples=sum(map(len,cal)),supports=tuple((s.body._namespace(),s.sha,len(s.refs)) for s in supports),models=models,calibration=calibration,source_authority=False,execution_permitted=False);return FitCapability(policy,supports),fe+ce
def pair_key(t,u):return f'{t}-{u}'
def fresh_pair_cal(cap):
 rows,supports,evidence=read_split(PAIR_CAL34,'cal');models=cap.policy['models']
 def threshold(errs,total):return dict(n=len(errs),total=total,threshold=min(.025,max(errs)+.002) if errs else None,max_error=max(errs) if errs else None)
 absdata=[]
 for t,pairs in enumerate(rows):
  errs=[]
  for x,y in pairs:
   p=predict(models['sparse'][t],x);r=residuals((p,p),x,y)
   if r['costs'] is not None:errs.append(r['costs'][0])
  absdata.append(threshold(errs,len(pairs)))
 comparator={};table={}
 for arm in ARMS:
  rr=[];pt={}
  for t,pairs in enumerate(rows):
   errs=[];per={u:[] for u in range(3) if u!=t}
   for j,(x,y) in enumerate(pairs):
    donor=tuple(rows[u][(j+1)%len(pairs)] for u in range(3));pred=predictions(arm,models,(0,1,2),x,donor);r=residuals(pred,x,y)
    if r['costs'] is not None:errs.append(r['costs'][t])
    for u in per:
     pair=residuals((pred[t],pred[u]),x,y)
     if pair['costs'] is not None:per[u].append(pair['costs'][0])
   rr.append(threshold(errs,len(pairs)))
   for u,errors in per.items():pt[pair_key(t,u)]=threshold(errors,len(pairs))
  comparator[arm]=tuple(rr);table[arm]=pt
 policy=dict(version=VERSION,frozen_fit_sha=cap.policy_sha,cal_worlds=PAIR_CAL34,supports=tuple((s.body._namespace(),s.sha,len(s.refs)) for s in supports),absolute=tuple(absdata),comparator=comparator,pair_table=table,margin_floor=.012,source_authority=False,execution_permitted=False)
 return GuardCal(cap,policy,supports),evidence
def pair_threshold(cal,arm,t,u):
 if t==u:return None,None,None
 a=cal.policy['pair_table'][arm][pair_key(t,u)]['threshold'];b=cal.policy['pair_table'][arm][pair_key(u,t)]['threshold'];return a,b,max(.012,a+b) if a is not None and b is not None else None
def compare(cal,arm,t,u,p,q,before,after):
 r=residuals((p,q),before,after);ta,tb,margin=pair_threshold(cal,arm,t,u);status='insufficient_pair_support';winner=None
 if r['costs'] is not None and margin is not None:
  a,b=r['costs'];status='no_direct_winner'
  if a<=ta and round(b-a,12)>=margin:winner=0;status='direct_winner'
  elif b<=tb and round(a-b,12)>=margin:winner=1;status='direct_winner'
 return dict(status=status,winner=winner,residual=r,thresholds=(ta,tb),margin=margin)
def pair_query(cal,prep,arm,all_pairs=True):
 if prep['status']!='current':return dict(status=prep['status'],preferred=None,pairs=(),blocked_pairs=())
 pair=prep['measurement'];keys=prep['keys'];types=prep['types'];pred=predictions(arm,cal.cap.policy['models'],types,pair.before,prep['exemplars']);wins=[set() for _ in keys];blocked=[];rows=[]
 for i in range(len(keys)):
  for j in range(i+1,len(keys)):
   r=compare(cal,arm,types[i],types[j],pred[i],pred[j],pair.before,pair.after);rows.append(dict(first=keys[i],second=keys[j],types=(types[i],types[j]),**r))
   if r['status']=='insufficient_pair_support':blocked.append((keys[i],keys[j]))
   elif r['winner']==0:wins[i].add(j)
   elif r['winner']==1:wins[j].add(i)
 dominant=tuple(i for i,v in enumerate(wins) if len(v)==len(keys)-1)
 if blocked and all_pairs:status='insufficient_pair_support';prefer=None
 elif len(dominant)==1:status='proposal_only';prefer=keys[dominant[0]]
 else:status='insufficient_pair_support' if blocked else 'no_unique_direct_dominator';prefer=None
 return dict(status=status,preferred=prefer,pairs=tuple(rows),blocked_pairs=tuple(blocked),direct_win_counts=tuple(len(v) for v in wins),all_pairs_required=all_pairs)
def pair_guard(view,prep):
 require(view.current(),'stale explicit pairwise guard view')
 if prep['status']!='current':return dict(status=prep['status'],compatible=False,checks=(),blockers=())
 require(prep['state']==view.state,'foreign pairwise guard scope');keys=prep['keys'];types=prep['types'];refs={v['key']:v['source_pair']['fingerprint'] for v in prep['bridge_refs']};models=view.cal.cap.policy['models']['sparse'];checks=[];blockers=[]
 for i,k in enumerate(keys):
  e=view.entries.get(k);require(e is not None and e.source_fingerprint==refs.get(k) and e.source_status=='observed','foreign actual current exemplar support')
  before,after=prep['exemplars'][i];own=predict(models[types[i]],before);ok=bool(e.compatible['absolute_compatible'])
  for j,other in enumerate(keys):
   if j==i:continue
   rival=predict(models[types[j]],before);r=compare(view.cal,'sparse',types[i],types[j],own,rival,before,after);wins=r['winner']==0;ok &= wins;checks.append(dict(exemplar=k,rival=other,types=(types[i],types[j]),source_fingerprint=e.source_fingerprint,absolute_compatible=e.compatible['absolute_compatible'],own_beats_rival=wins,**r))
  if not ok:blockers.append(k)
 require(view.current(),'source changed during pairwise guard');return dict(status='current' if not blockers else 'current_pairwise_guard_abstain',compatible=not blockers,checks=tuple(checks),blockers=tuple(blockers))
def apply_guard(prep,g,r):
 if prep['status']!='current':return r|dict(pair_guard=g)
 if not g['compatible']:return r|dict(status='current_pairwise_guard_abstain',preferred=None,pair_guard=g)
 return r|dict(pair_guard=g)
def pair_frame(view,cue,prep,base,result):
 require(view.current() and prep['state']==view.state,'stale pairwise transfer proof')
 diagnostic=base|dict(status='transfer_diagnostic_only',preferred=None);under=json.loads(make_frame(view.cap,view.bp,cue,prep,diagnostic,'sparse'));data=dict(version=VERSION,owner=view.bp.body._namespace(),state=view.state,request_sha=sha256(cue.wire()).hexdigest(),fit_policy_sha=view.cap.policy_sha,pair_cal_policy_sha=view.cal.policy_sha,current_guard_manifest_sha=view.manifest_sha,guard_calibration=view.cal.wire(),path_and_measurement=under,relevant_records=tuple(view.entries[k].wire() for k in prep['keys']),result=result,source_authority=False,execution_permitted=False)
 wire=encode(data);require(len(wire)<=4<<20 and view.current(),'pairwise proof budget/stale source');return wire
class PairPublic:
 def __init__(self,view):require(type(view)is CompatibilityView,'actual pairwise current source view');self.view=view;self._issued=view
 def solve(self,cue):
  require(self.view is self._issued and type(cue)is TransferCue,'typed pairwise transfer request')
  if not self.view.current():return encode(dict(version=VERSION,owner=self.view.bp.body._namespace(),state=self.view.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),result=dict(status='explicit_rebind_required',preferred=None,pairs=()),source_authority=False,execution_permitted=False))
  try:
   prep=prepare_transfer(self.view.bp,cue);g=pair_guard(self.view,prep);r=apply_guard(prep,g,pair_query(self.view.cal,prep,'sparse'));base=model_result(self.view.cap,prep,'sparse');return pair_frame(self.view,cue,prep,base,r)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   return encode(dict(version=VERSION,owner=self.view.bp.body._namespace(),state=self.view.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),result=dict(status='proof_or_budget_refused',preferred=None,pairs=()),source_authority=False,execution_permitted=False))
 def verify(self,prior,cue):
  if type(prior)is not bytes:return False
  try:return prior==self.solve(cue)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
