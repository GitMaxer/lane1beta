"""Actual current paired exemplar compatibility on ALL relevant source rivals."""
from dataclasses import dataclass,asdict
from hashlib import sha256
from types import MappingProxyType
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha
from source33 import GUARD_CAL,build_pair_world,BRIDGE
from pairs32 import read_pair,Support
from model32 import ARMS,predictions,residuals,predict
from transfer32 import FitCapability,TransferCue,prepare_transfer,model_result,make_frame
from path31 import BridgePublic
VERSION='hkb.transfer-current-domain-guard.v1'
class GuardCal:
 def __init__(self,cap,policy,supports):
  require(type(cap)is FitCapability,'frozen transfer fit required');self.cap=cap;self.policy=policy;self.policy_sha=sha(policy);self.supports=tuple(supports);self._issued=(cap,policy,self.policy_sha,self.supports);self.retired=False
 def current(self):
  require(self._issued[0] is self.cap and self._issued[1] is self.policy and self._issued[2]==self.policy_sha==sha(self.policy) and self._issued[3] is self.supports,'changed current guard calibration')
  if self.retired:return 'support_invalidated'
  c=self.cap.current()
  if c!='current':return c
  for s in self.supports:
   status=s.check()
   if status=='support_invalidated':self.retired=True;return status
   if status=='support_pending':return status
  return 'current'
 def wire(self):return dict(policy_sha=self.policy_sha,support=tuple(s.wire() for s in self.supports),retired=self.retired)
def calibrate_guard(cap):
 require(cap.current()=='current','frozen actual fit proof required');rows=[[] for _ in range(3)];supports=[];evidence=[]
 for seed in GUARD_CAL:
  w=build_pair_world(seed,'cal');refs=[];records=[]
  for t,k in w['spec']:
   pair,status=read_pair(w['body'],k);require(status=='observed','unqualified actual guard cal source');rows[t].append((pair.before,pair.after));refs.append(pair.ref);records.append(dict(type=t,keys=k,source_fingerprint=pair.ref.fingerprint,source_ids=pair.ref.source_ids,before_facets=len(pair.before.rows),after_facets=len(pair.after.rows)))
  s=Support(w['body'],tuple(refs));supports.append(s);evidence.append(dict(seed=seed,owner=w['body']._namespace(),state=w['body']._state(),source_proof_sha=s.sha,rows=records))
 def threshold(errs,total):return dict(n=len(errs),total=total,threshold=min(.025,max(errs)+.002) if errs else None,max_error=max(errs) if errs else None,median=float(__import__('numpy').median(errs)) if errs else None)
 absolute=[]
 for t,pairs in enumerate(rows):
  errs=[]
  for before,after in pairs:
   p=predict(cap.policy['models']['sparse'][t],before);r=residuals((p,p),before,after)
   if r['costs'] is not None:errs.append(r['costs'][0])
  absolute.append(threshold(errs,len(pairs)))
 comparator={}
 for arm in ARMS:
  rr=[]
  for t,pairs in enumerate(rows):
   errs=[]
   for j,(before,after) in enumerate(pairs):
    donor=tuple(rows[u][(j+1)%len(pairs)] for u in range(3));res=residuals(predictions(arm,cap.policy['models'],(0,1,2),before,donor),before,after)
    if res['costs'] is not None:errs.append(res['costs'][t])
   rr.append(threshold(errs,len(pairs)))
  comparator[arm]=tuple(rr)
 policy=dict(version=VERSION,frozen_fit_sha=cap.policy_sha,cal_worlds=GUARD_CAL,supports=tuple((s.body._namespace(),s.sha,len(s.refs)) for s in supports),absolute=tuple(absolute),comparator=comparator,margin_floor=.012,source_authority=False,execution_permitted=False);return GuardCal(cap,policy,supports),evidence
def compatibility(cal,t,pair):
 models=cal.cap.policy['models']['sparse'];thr=cal.policy['absolute'];p=predict(models[t],pair.before);ar=residuals((p,p),pair.before,pair.after);ac=ar['costs'][0] if ar['costs'] is not None else None;ta=thr[t]['threshold'];absolute=ac is not None and ta is not None and ac<=ta
 ds=residuals(tuple(predict(m,pair.before) for m in models),pair.before,pair.after);cost=ds['costs'];disc=False;gap=None
 if absolute and cost is not None and all(x['threshold'] is not None for x in thr):
  gap=min(round(cost[j]-cost[t],12)-max(cal.policy['margin_floor'],ta+thr[j]['threshold']) for j in range(3) if j!=t);disc=cost[t]<=ta and gap>=0
 return dict(absolute_compatible=bool(absolute),discriminative_compatible=bool(disc),absolute_residual=ar,discriminative_residual=ds,absolute_threshold=ta,discrimination_slack=gap)
@dataclass(frozen=True)
class Entry:
 key:tuple
 type:int
 source_status:str
 source_fingerprint:str|None
 compatible:dict|None
 def wire(self):return asdict(self)
class CompatibilityView:
 def __init__(self,cap,cal,bp):
  require(type(cap)is FitCapability and type(cal)is GuardCal and cal.cap is cap and type(bp)is BridgePublic,'typed current transfer guard view');self.cap=cap;self.cal=cal;self.bp=bp;self.entries=None;self.manifest=None;self.rebind()
 def rebind(self):
  require(self.cal.current()=='current','invalid guard source support');st=self.bp.current_surface();self.bp.index.current();records={}
  for k,r in self.bp.index.records.items():
   t=BRIDGE.index(k[3])
   if r.status!='qualified':records[k]=Entry(k,t,'source_unqualified',None,None);continue
   reverse=k[:4]+(k[6],r.target,k[4]);pair,status=read_pair(self.bp.body,(k,reverse))
   if status!='observed':records[k]=Entry(k,t,status,None,None);continue
   require(pair.ref.source_ids==tuple(x[0] for x in r.pins),'current exemplar paired bridge source mismatch')
   records[k]=Entry(k,t,status,pair.ref.fingerprint,compatibility(self.cal,t,pair))
  require(self.bp.current_surface()==st,'source changed during guard rebind');self.bp.index.current();self.entries=MappingProxyType(records);self.state=st;self.bridge_manifest_sha=self.bp.index.manifest_sha;self.support_pin=sha((self.cap.wire(),self.cal.wire()));self.manifest=encode(dict(owner=self.bp.body._namespace(),state=st,bridge_manifest_sha=self.bridge_manifest_sha,fit_policy_sha=self.cap.policy_sha,guard_policy_sha=self.cal.policy_sha,support_pin=self.support_pin,records=tuple(e.wire() for e in records.values()),source_authority=False));self.manifest_sha=sha256(self.manifest).hexdigest();self._issued=(self.cap,self.cal,self.bp,self.entries,self.state,self.bridge_manifest_sha,self.support_pin,self.manifest,self.manifest_sha);require(self.current(),'guard rebind not current');return dict(status='current',records=len(records),source_replayed=False)
 def current(self):
  require(self._issued[:4]==(self.cap,self.cal,self.bp,self.entries) and self.entries is self._issued[3] and self._issued[4:]==(self.state,self.bridge_manifest_sha,self.support_pin,self.manifest,self.manifest_sha) and sha256(self.manifest).hexdigest()==self.manifest_sha,'untrusted current exemplar guard capability')
  if self.cal.current()!='current':return False
  st=self.bp.current_surface()
  if st!=self.state or self.bp.index.state!=st or self.bp.index.manifest_sha!=self.bridge_manifest_sha or sha((self.cap.wire(),self.cal.wire()))!=self.support_pin:return False
  self.bp.index.current();require(self.manifest==encode(dict(owner=self.bp.body._namespace(),state=st,bridge_manifest_sha=self.bridge_manifest_sha,fit_policy_sha=self.cap.policy_sha,guard_policy_sha=self.cal.policy_sha,support_pin=self.support_pin,records=tuple(e.wire() for e in self.entries.values()),source_authority=False)),'guard record content changed')
  return True
def guarded(view,prep,base,mode):
 require(mode in ('absolute','discriminative'),'unknown current guard policy')
 if not view.current():return dict(status='explicit_rebind_required',preferred=None,rank=(),blockers=(),guard=mode)
 if prep['status']!='current':return base|dict(blockers=(),guard=mode)
 require(prep['state']==view.state,'foreign guard preparation');refs={v['key']:v['source_pair']['fingerprint'] for v in prep['bridge_refs']};block=[]
 for key in prep['keys']:
  e=view.entries.get(key);require(e is not None and e.source_fingerprint==refs.get(key) and e.source_status=='observed','foreign or stale actual bridge exemplar')
  if not e.compatible[mode+'_compatible']:block.append(key)
 if block:return base|dict(status='current_exemplar_guard_abstain',preferred=None,blockers=tuple(block),guard=mode)
 return base|dict(blockers=(),guard=mode)
def pertype_result(cal,prep,arm):
 if prep['status']!='current':return dict(status=prep['status'],preferred=None,rank=(),residual=None)
 pair=prep['measurement'];ps=predictions(arm,cal.cap.policy['models'],prep['types'],pair.before,prep['exemplars']);res=residuals(ps,pair.before,pair.after);thresholds=tuple(cal.policy['comparator'][arm][t]['threshold'] for t in prep['types'])
 if res['costs'] is None or any(t is None for t in thresholds):return dict(status='insufficient_common_support',preferred=None,rank=(),residual=res)
 order=sorted(range(len(prep['keys'])),key=lambda i:(res['costs'][i],prep['keys'][i]));i=order[0];margin=min(round(res['costs'][j]-res['costs'][i],12)-max(.012,thresholds[i]+thresholds[j]) for j in order[1:]);status='residual_abstain' if res['costs'][i]>thresholds[i] else 'ambiguous_transfer' if margin<0 else 'proposal_only'
 return dict(status=status,preferred=prep['keys'][i] if status=='proposal_only' else None,rank=tuple((prep['keys'][j],res['costs'][j]) for j in order),residual=res,slack=margin)
def guarded_frame(view,cue,prep,base,result):
 require(view.current() and prep['state']==view.state,'stale source guard proof');diagnostic=base|dict(status='transfer_diagnostic_only',preferred=None);under=json.loads(make_frame(view.cap,view.bp,cue,prep,diagnostic,'sparse'))
 wire=encode(dict(version=VERSION,owner=view.bp.body._namespace(),state=view.state,request_sha=sha256(cue.wire()).hexdigest(),fit_policy_sha=view.cap.policy_sha,guard_policy_sha=view.cal.policy_sha,guard_manifest_sha=view.manifest_sha,guard_calibration=view.cal.wire(),relevant_records=tuple(view.entries[k].wire() for k in prep['keys']),path_and_measurement=under,result=result,source_authority=False,execution_permitted=False));require(len(wire)<=4<<20 and view.current(),'guard proof budget/stale source');return wire
class GuardPublic:
 def __init__(self,view):require(type(view)is CompatibilityView,'typed compatibility source view');self.view=view;self._issued=view
 def solve(self,cue):
  require(self.view is self._issued and type(cue)is TransferCue,'typed current guard query')
  if not self.view.current():return encode(dict(version=VERSION,owner=self.view.bp.body._namespace(),state=self.view.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),result=dict(status='explicit_rebind_required',preferred=None,rank=()),source_authority=False,execution_permitted=False))
  try:
   prep=prepare_transfer(self.view.bp,cue);base=model_result(self.view.cap,prep,'sparse');r=guarded(self.view,prep,base,'discriminative');return guarded_frame(self.view,cue,prep,base,r)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   return encode(dict(version=VERSION,owner=self.view.bp.body._namespace(),state=self.view.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),result=dict(status='proof_or_budget_refused',preferred=None,rank=()),source_authority=False,execution_permitted=False))
 def verify(self,prior,cue):
  if type(prior)is not bytes:return False
  try:return prior==self.solve(cue)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
