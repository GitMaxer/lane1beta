"""Fixed source-only skew role carrier; no adaptive operator, teacher, target or hidden labels."""
import hashlib,math,numpy as np,torch
from skew_role_operator_v33 import OperatorChart,geometry_check
from local_identity_geometry_v29 import Registry,xsha
from source_hidden import source_key
ARMS=('source_cue','skew_fixed','common_cue_sham','skew_deranged')
def req(x,m):
 if not x:raise RuntimeError(m)
def setup(sources):
 g={}
 for s in sources:
  if s.split=='train':
   _,role,ref=source_key(s);g.setdefault(ref,set()).add(role)
 req(len(g)==4 and all(v=={'sender','recipient'}for v in g.values()),'only complete literal TRAIN roster')
 reg=Registry(tuple(sorted(g)),capacity=32);chart=OperatorChart(reg);flip=frozenset(sorted(g,key=lambda r:hashlib.sha256(r.encode()).digest())[:2]);req(flip=={'Monica','Trevor'},'frozen source-only balanced sign');return chart,flip
def install(g11,sources):
 old=g11.transport;chart,flip=setup(sources)
 def transport(q,key,mode):
  req(mode in ARMS and type(key)is tuple and len(key)==3 and key[0]=='observed_badge_role'and key[1] in ('sender','recipient') and q.device.type=='cpu'and q.dtype==torch.float32 and q.shape==(64,)and bool(torch.isfinite(q).all()),'actual source-only native64')
  _,role,ref=key
  if chart.reg.slot(ref)is None:return q,dict(status='stock_unknown_no_transport',angle=0.)
  if mode in ('source_cue','common_cue_sham'):return old(q,key,mode)
  r=({'sender':'recipient','recipient':'sender'}[role] if mode=='skew_deranged'and ref in flip else role);d=chart.direction(ref,r,'fixed');a=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(a))
  if n<=1e-12:return q,dict(status='zero_no_cue',angle=0.)
  u=a/n;t=d-float(d@u)*u;tn=float(np.linalg.norm(t));req(tn>1e-8,'nondegenerate tangent');y=(n*(math.cos(.35)*u+math.sin(.35)*t/tn)).astype(np.float32);z=y.astype(np.float64);nn=float(np.linalg.norm(z));angle=math.acos(float(np.clip((z@u)/nn,-1,1)));req(abs(nn/n-1)<2e-6 and abs(angle-.35)<2e-6,'matched actual angle/norm');return torch.from_numpy(y),dict(status='transported',angle=angle,norm_before=n,norm_after=nn,anchor_sha=xsha(d),identity_anchor_sha=xsha(chart.reg.identity(ref)),operator_sha=xsha(chart.fixed),deranged_flip=(mode=='skew_deranged'and ref in flip))
 g11.transport=transport;return old,dict(operator=xsha(chart.fixed),geometry=geometry_check(chart.fixed),flipped_refs=sorted(flip),registry=chart.reg.snapshot(),adaptive=False,teacher_access=False)
