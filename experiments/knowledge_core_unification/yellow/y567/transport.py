"""Read-only instrumented transport receipt verifiers, no causal effect claim.
Actual native recorder must furnish raw current products/connector outputs
at indicated execution sites; existing post-competition frame alone cannot.
Raw arrays/weights stay caller-local. Compact receipts hash actual evidence.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y567.edge_g import require,pin,digest,fingerprint,architecture

def stamp(v):return dict(v,sha=digest(v))
def body(v):
 require(v['sha']==digest({k:x for k,x in v.items() if k!='sha'}),'instrumented transport receipt SHA');return {k:x for k,x in v.items() if k!='sha'}
def pair(v):return (v.numerator,v.denominator)
def energy(a):
 return sum((F(float(v))**2 for v in np.asarray(a).ravel()),F(0))
def float32(a,shape):
 a=np.asarray(a);require(a.dtype==np.float32 and a.shape==shape and np.isfinite(a).all(),'actual finite CPU FP32 transport observation');return a
def exact(a,b):return fingerprint(a)==fingerprint(b)
def kind(v):
 require(v in ('native_instrumented','synthetic'),'explicit instrumented evidence regime');return v

def verify_feedback_transport(graph,scope,h,obs,reads,targets,*,evidence_kind):
 """Read-only proof of actual ordered signed connector outputs entering
 target x_fb. 'read' is separate from nonzero transport, and neither is a
 causal effect on target spike. Inputs and outputs are captured at native
 connector.forward and actual col.step call; no guessed prior state.
 """
 import torch
 from experiments.knowledge_core_unification.yellow.y567.feedback import FeedbackScope
 kind(evidence_kind);scope.validate(graph,h);body(obs);require(obs['scope_sha']==scope.identity and obs['physical_authority'] is False,'same actual previous tick/root observation')
 lookup={e.identity:e for e in graph.edges};expected=[]
 for dst in obs['active_targets']:
  for src in tuple(dict.fromkeys(((dst-1)%graph.zones,(dst-2)%graph.zones))):
   if (src,dst) in lookup:expected.append((src,dst))
 require([tuple(r['edge']) for r in reads]==expected,'exact actual native predecessor read order, no missing/extra edge')
 require([r['target'] for r in targets]==obs['active_targets'],'actual active target x_fb call ordering')
 grouped={};out=[];shape=(1,graph.population)
 for r,eid in zip(reads,expected,strict=True):
  e=lookup[eid];require(r['tick']==scope.tick and r['root_sha']==scope.root_sha and r['index_sha']==e.index_sha and r['weight_sha']==e.weight_sha,'current actual connector/root/index/weight pin')
  a=float32(r['source_event'],shape);v=float32(r['output'],shape);src,dst=eid
  require(fingerprint(a)==obs['previous_event_sha'][src] and bool(np.any(a))==obs['nonzero'][src],'exact t−1 native source event delivered to connector')
  require(np.any(a) or not np.any(v),'zero source event cannot produce nonzero bias-free connector output')
  require(e.nonzero or not np.any(v),'zero connector cannot produce nonzero output')
  grouped.setdefault(dst,[]).append(v)
  out.append(dict(edge=eid,sender=('feedback_incoming',dst),source_event_sha=fingerprint(a),output_sha=fingerprint(v),nonzero_source=bool(np.any(a)),nonzero_transport=bool(np.any(v)),measure=pair(energy(v)),read=True))
 for t in targets:
  dst=t['target'];ss=float32(t['connector_sum'],shape);xf=float32(t['actual_x_fb'],shape)
  a=torch.zeros(shape,dtype=torch.float32)
  for v in grouped.get(dst,[]):a=a+torch.from_numpy(v.copy())
  require(exact(a.numpy(),ss),'exact ordered native signed connector accumulation before workspace')
  ws=t.get('workspace')
  if ws is not None:a=a+torch.from_numpy(float32(ws,shape).copy())
  require(exact(a.numpy(),xf),'actual target x_fb including explicit workspace additive input')
  for x in out:
   if x['edge'][1]==dst:x['target_input_sha']=fingerprint(xf)
 data=dict(kind=kind(evidence_kind),lane='feedback_signed_output_energy',owner_pin=scope.owner_pin,graph_sha=graph.identity,root_sha=scope.root_sha,source_pin=scope.source_pin,scope_sha=scope.identity,tick=scope.tick,context=scope.context,observation_sha=obs['sha'],rows=out,physical_authority=False,causal_effect=False,scope_limit='actual signed connector read/output into x_fb; not target-spike causality')
 return stamp(data)

def verify_mesh_transport(graph,scope,h,raw,*,evidence_kind):
 """Verify fully instrumented raw native dense CPU B=1 Mesh current trace.
 The recorder must capture actual products and aggregate intermediate
 tensors at native sites, not substitute a post-hoc reconstruction. Exact
 ordered scatter before physiological gains; recurrence identity separate.
 Raw weights/products remain local. Per-edge measure is raw product squared
 gated by observed selected lane, *not* causal contribution or normalized
 final activity. Signed block feedback uses separate verifier.
 """
 import torch
 kind(evidence_kind);scope.validate(graph,h);z=graph.zones;p=graph.population;k=graph.fanout;B=1
 a=np.asarray(raw['zone_targets']);b=np.asarray(raw['recurrent_targets']);w=float32(raw['zone_weights_map'],(z,p,k));v=float32(raw['recurrent_weights_map'],(p,k))
 require(np.all(w>=0) and np.all(v>=0),'actual positive native Mesh weights')
 zc={e.cost for e in graph.edges if e.kind=='zonal'};rc={e.cost for e in graph.edges if e.kind=='recurrent'};require(len(zc)<=1 and len(rc)<=1,'explicit edge cost policy')
 expected=architecture(graph.owner_pin,graph.generation,a,w>0,b,v>0,digest([fingerprint(w),fingerprint(v)]),zonal_cost=next(iter(zc),1),recurrent_cost=next(iter(rc),1));require(expected==graph,'same actual current Mesh graph/weight pin')
 sp=float32(raw['spikes'],(z,B,p));prior=float32(raw['prior_state'],(B,p));require(np.all((sp==0)|(sp==1)) and np.all(prior>=0),'actual native source and recurrent before-state')
 zp=float32(raw['zonal_raw_products'],(z,B,p,k));rp=float32(raw['recurrent_raw_products'],(B,p,k));proj=float32(raw['projected'],(z,B,p));rf=float32(raw['recurrent_field'],(B,p));qual=float32(raw['qualified'],(z,B,p))
 def T(x):return torch.from_numpy(np.ascontiguousarray(x).copy())
 zprod=T(sp).clamp_min(0.).unsqueeze(-1)*T(w).unsqueeze(1);rprod=T(prior).unsqueeze(-1)*T(v).unsqueeze(0)
 require(exact(zprod.numpy(),zp) and exact(rprod.numpy(),rp),'actual raw edge products match current inputs and weights')
 pp=torch.zeros(z,B,p,dtype=torch.float32);targets=T(a).unsqueeze(1).expand(z,B,p,k)
 pp.scatter_add_(2,targets.reshape(z,B,-1),T(zp).reshape(z,B,-1))
 ff=torch.zeros(B,p,dtype=torch.float32);ff.scatter_add_(1,T(b).unsqueeze(0).expand(B,p,k).reshape(B,-1),T(rp).reshape(B,-1))
 require(exact(pp.numpy(),proj) and exact(ff.numpy(),rf),'exact actual ordered forward scatter replay')
 zw=float32(raw['zone_participation'],(z,));lg=float32(raw['local_gain'],(z,));ne=float32(raw['ne_gain'],(z,));release=float(raw['global_release_gain']);retention=float(raw['retention'])
 require(np.isfinite(release) and np.isfinite(retention) and 0<=release<=2 and .35<=retention<=.92 and np.all(lg>=0) and np.all(ne>=0),'actual physiology factor ranges')
 q=T(proj)*T(zw).clamp_min(0.).view(z,1,1)*T(lg).view(z,1,1)*T(ne).view(z,1,1)*release
 require(exact(q.numpy(),qual),'exact native post-sum physiological factors')
 ri=.85*T(prior);rg=.15*T(rf);re=retention*(ri+rg)
 require(exact(ri.numpy(),float32(raw['recurrent_identity'],(B,p))) and exact(rg.numpy(),float32(raw['recurrent_graph'],(B,p))) and exact(re.numpy(),float32(raw['recurrent_candidate'],(B,p))),'actual recurrence identity/graph separated')
 winner,wzone=q.max(dim=0);wzone=torch.where(winner>0,wzone,torch.full_like(wzone,-1));activity=torch.maximum(winner,re).clamp(0,2);source=torch.where(activity>0,torch.where(re>winner,torch.full_like(wzone,-2),wzone),torch.full_like(wzone,-1))
 wz=np.asarray(raw['winner_zone']);fs=np.asarray(raw['final_source'])
 require(wz.shape==fs.shape==(B,p) and wz.dtype==fs.dtype==np.int64 and exact(wzone.numpy(),wz) and exact(source.numpy(),fs) and exact(activity.numpy(),float32(raw['activity'],(B,p))),'actual native zonal/recurrent competition result')
 out=[]
 for e in graph.edges:
  if e.kind=='zonal':v0=zp[e.zone,0,e.source,e.slot];selected=bool(fs[0,e.target]==e.zone)
  else:v0=rp[0,e.source,e.slot];selected=bool(fs[0,e.target]==-2)
  out.append(dict(edge=e.identity,sender=e.sender,raw_product_sha=fingerprint(np.asarray([v0],dtype='f4')),positive=bool(v0>0),selected_lane=selected,measure=pair(F(float(v0))**2 if selected else F(0))))
 data=dict(kind=kind(evidence_kind),lane='mesh_selected_raw_product_energy',owner_pin=scope.owner_pin,graph_sha=graph.identity,root_sha=scope.root_sha,source_pin=scope.source_pin,scope_sha=scope.identity,tick=scope.tick,context=scope.context,trace_sha=digest([fingerprint(sp),fingerprint(prior),fingerprint(zp),fingerprint(rp),fingerprint(proj),fingerprint(rf),fingerprint(qual),fingerprint(fs),fingerprint(activity.numpy())]),rows=out,physical_authority=False,causal_effect=False,scope_limit='raw actual positive sparse edge products and selected native lane, recurrence identity separate; no individual causal effect')
 return stamp(data)
