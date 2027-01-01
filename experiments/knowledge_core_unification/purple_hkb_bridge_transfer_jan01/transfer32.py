"""Current source-qualified transfer proposal, not path or bridge admission."""
from dataclasses import dataclass
from hashlib import sha256
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from factor import sha
from source32 import FIT,CAL,INPUT,IROLES,BRIDGE,build_pair_world,pairkeys
from pairs32 import read_pair,Support
from model32 import ARMS,fit_models,calibrate,predictions,residuals,select
from path31 import BridgePublic,graph_bridge,frame_bridge,dp_strict,PathCue
VERSION='hkb.typed-paired-transfer-proposal.v1'
class FitCapability:
 def __init__(self,policy,supports):
  self.policy=policy;self.policy_sha=sha(policy);self.supports=tuple(supports);self._issued=(self.policy,self.policy_sha,self.supports);self.retired=False
 def current(self):
  require(self._issued[0] is self.policy and self._issued[1]==self.policy_sha==sha(self.policy) and self._issued[2] is self.supports,'changed transfer policy capability')
  if self.retired:return 'support_invalidated'
  pending=False
  for s in self.supports:
   status=s.check()
   if status=='support_invalidated':self.retired=True;return status
   pending |= status=='support_pending'
  return 'support_pending' if pending else 'current'
 def wire(self):return dict(policy_sha=self.policy_sha,support=tuple(s.wire() for s in self.supports),retired=self.retired)
def fit_policy():
 fit=[[] for _ in range(3)];cal=[[] for _ in range(3)];supports=[];world_evidence=[]
 for split,seeds,target in (('fit',FIT,fit),('cal',CAL,cal)):
  for seed in seeds:
   w=build_pair_world(seed,split);refs=[];rows=[]
   for t,k in w['spec']:
    pair,status=read_pair(w['body'],k);require(status=='observed','unqualified actual fit/cal support pair');target[t].append((pair.before,pair.after));refs.append(pair.ref);rows.append(dict(type=t,keys=k,source_fingerprint=pair.ref.fingerprint,source_ids=pair.ref.source_ids,before_facets=len(pair.before.rows),after_facets=len(pair.after.rows)))
   s=Support(w['body'],tuple(refs));supports.append(s);world_evidence.append(dict(seed=seed,split=split,owner=w['body']._namespace(),state=w['body']._state(),source_proof_sha=s.sha,rows=rows))
 models=fit_models(fit);calibration=calibrate(models,cal);policy=dict(version='hkb.theta-bridge32.v1',fit_worlds=FIT,cal_worlds=CAL,fit_examples=sum(map(len,fit)),cal_examples=sum(map(len,cal)),supports=tuple((s.body._namespace(),s.sha,len(s.refs)) for s in supports),models=models,calibration=calibration,source_authority=False,execution_permitted=False);return FitCapability(policy,supports),world_evidence
@dataclass(frozen=True)
class TransferCue:
 path:PathCue
 hop:int
 measurement:tuple
 def __post_init__(self):
  require(type(self.path)is PathCue and type(self.hop)is int and 0<self.hop<len(self.path.cues) and type(self.measurement)is tuple and len(self.measurement)==2 and all(type(k)is tuple and len(k)==7 and all(type(v)is str if i!=2 else type(v)is int for i,v in enumerate(k)) for k in self.measurement),'bounded actual paired transfer request')
 def wire(self):return encode(dict(version='hkb.transfer-cue.v1',path=json.loads(self.path.wire()),hop=self.hop,measurement=self.measurement))
def alternatives(g,hop):
 # All completed exact source paths, not a local positive-only shortlist.
 d=len(g['layers'])-1;live={(d,n) for n in g['layers'][-1]};claims=[];nonbridge=False
 for j in reversed(range(d)):
  for node in g['layers'][j]:
   state=(j,node)
   for edge,dest in g['adj'].get(state,()):
    if (j+1,dest) not in live:continue
    live.add(state)
    if j==hop:
     require(type(edge)is tuple and len(edge)==2,'typed bridge path edge');_,bid=edge
     if bid is None:nonbridge=True
     else:claims.append((node,bid,dest))
 if (0,None) not in live or nonbridge or not claims:return None,'unbounded_transfer_alternatives'
 if len({x[0] for x in claims})!=1:return None,'ambiguous_transfer_scope'
 keys=tuple(sorted({x[1] for x in claims}))
 if len(keys)<2:return None,'no_competing_bridge_keys'
 return keys,'current'
def prepare_transfer(bp,cue,g=None):
 require(type(bp)is BridgePublic and type(cue)is TransferCue,'typed current transfer surface');a=bp.public.a;st=bp.current_surface()
 if st[1] is None or bp.retired or bp.public.retired or bp.index.state!=st or a.state!=st:return dict(status='source_not_current',state=st,path=None,measurement=None,keys=(),types=(),exemplars=(),bridge_refs=())
 bp.index.current();kf,kr=cue.measurement;require(kf[:5]==(a.tag,'query-registry',0,INPUT,IROLES[0]) and kr[:5]==(a.tag,'query-registry',0,INPUT,IROLES[1]) and kf[6]==IROLES[1] and kr[6]==IROLES[0],'foreign or typed-route-labeled transfer measurement')
 g=graph_bridge(a,bp.index,cue.path) if g is None else g;r=dp_strict(g)[0];wire=frame_bridge(a,bp.index,cue.path,g,r);base=dict(state=st,path=wire,path_result=r,measurement=None,keys=(),types=(),exemplars=(),bridge_refs=())
 if r['status']!='ambiguous_paths':return base|dict(status='source_path_not_ambiguous')
 keys,status=alternatives(g,cue.hop)
 if status!='current':return base|dict(status=status)
 pair,pstatus=read_pair(a.body,cue.measurement)
 if pstatus!='observed':return base|dict(status='measurement_'+pstatus)
 exemplars=[];refs=[];types=[]
 for key in keys:
  actual=bp.index.records.get(key);require(actual is not None and actual.status=='qualified' and key in g['bridge_evidence'] and g['bridge_evidence'][key]['read'] is not None,'missing current actual bridge evidence')
  # Actual reverse orientation proves source-attested BEFORE, forward AFTER.
  rev=key[:4]+(key[6],actual.target,key[4]);ex,status=read_pair(a.body,(key,rev));require(status=='observed' and ex.ref.source_ids==tuple(x[0] for x in actual.pins),'actual paired bridge exemplar source mismatch')
  types.append(BRIDGE.index(key[3]));exemplars.append((ex.before,ex.after));refs.append(dict(key=key,type=key[3],source_pair=ex.wire()))
 require(bp.current_surface()==st,'source changed during transfer preparation');bp.index.current()
 return base|dict(status='current',measurement=pair,keys=keys,types=tuple(types),exemplars=tuple(exemplars),bridge_refs=tuple(refs))
def model_result(cap,prep,arm):
 require(arm in ARMS,'unknown transfer comparison')
 if prep['status']!='current':return dict(status=prep['status'],preferred=None,rank=(),residual=None)
 pair=prep['measurement'];p=predictions(arm,cap.policy['models'],prep['types'],pair.before,prep['exemplars']);res=residuals(p,pair.before,pair.after);r=select(prep['keys'],res,cap.policy['calibration'][arm]);return r|dict(residual=res)
def make_frame(cap,bp,cue,prep,result,arm):
 # Actual source path result remains unchanged even if transfer recommends a key.
 st=bp.current_surface();require(st==prep['state'],'stale transfer proof input');path=json.loads(prep['path']) if prep['path'] is not None else None;pair=prep['measurement'];data=dict(version=VERSION,owner=bp.body._namespace(),state=st,carrier_authority=bp.public.a.authority,bridge_manifest_sha=bp.index.manifest_sha if bp.index.state==st else None,factor_manifest_sha=bp.public.a.manifest_sha if bp.public.a.state==st else None,request_sha=sha256(cue.wire()).hexdigest(),operator=arm,policy_sha=cap.policy_sha,support=cap.wire(),path_proof=path,path_proof_sha=sha256(prep['path']).hexdigest() if prep['path'] else None,source_measurement=pair.wire() if pair else None,bridge_alternatives=prep['bridge_refs'],result=result,source_authority=False,execution_permitted=False)
 wire=encode(data);require(len(wire)<=4<<20,'transfer public proof budget');return wire
class TransferPublic:
 def __init__(self,cap,bp):
  require(type(cap)is FitCapability and type(bp)is BridgePublic,'actual frozen paired transfer/source capability');self.cap=cap;self.bp=bp;self._issued=(cap,bp)
 def solve(self,cue):
  require((self.cap,self.bp)==self._issued and type(cue)is TransferCue,'typed current transfer request');current=self.cap.current()
  if current!='current':
   return encode(dict(version=VERSION,owner=self.bp.body._namespace(),state=self.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),policy_sha=self.cap.policy_sha,support=self.cap.wire(),result=dict(status=current,preferred=None,rank=()),source_authority=False,execution_permitted=False))
  try:
   prep=prepare_transfer(self.bp,cue);result=model_result(self.cap,prep,'sparse');return make_frame(self.cap,self.bp,cue,prep,result,'sparse')
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):
   return encode(dict(version=VERSION,owner=self.bp.body._namespace(),state=self.bp.current_surface(),request_sha=sha256(cue.wire()).hexdigest(),policy_sha=self.cap.policy_sha,support=self.cap.wire(),result=dict(status='proof_or_budget_refused',preferred=None,rank=()),source_authority=False,execution_permitted=False))
 def verify(self,prior,cue):
  if type(prior)is not bytes:return False
  try:return prior==self.solve(cue)
  except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
