#!/usr/bin/env python3
"""W25 isolated current-native writer gate. Training only, one instance, no default/runtime file changes."""
from __future__ import annotations
import ast,contextlib,hashlib,inspect,math,textwrap,threading,types
import torch
SOURCE_SHA="1eb26fa61a3c04319ee7a2950cb34ec3f0b8e7e950a5fc89b9f3138e454829e8"
RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
MODES=("stock_observe","onset_matched","eos_matched","content_only","freeze")
EOS=50256
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(x):
 a=x.detach().cpu().contiguous().numpy();return hashlib.sha256(a.tobytes()).hexdigest()
def pos_role(position,target,onset,eos):
 if (type(position)is not int or position<0 or type(target)is not int or target<0 or type(eos)is not int or eos<0 or type(onset)is not bool or onset!=(position==0)or onset and target==eos):raise ValueError("invalid native teacher chronology")
 return "STOP"if target==eos else"ONSET"if onset else"CONTINUE"
def cap_from_acquisition(rows):
 # Fixed train-only potential applied norm quantile (min), never heldout/output-informed.
 vals=[float(r["raw_applied_norm"])for r in rows if r.get("scored")and r.get("role")in("ONSET","STOP")]
 if not vals or {r["role"]for r in rows if r.get("scored")and r.get("role")in("ONSET","STOP")}!={"ONSET","STOP"}or any(not math.isfinite(x)or x<=0 for x in vals):raise ValueError("unqualified A writer calibration")
 cap=min(.05,.25*min(vals))
 if cap<1e-4:raise ValueError("represented budget below predeclared meaningful floor")
 return cap
def direction(U,old,alpha,role,mode,cap=None):
 if (mode not in MODES or role not in("ONSET","CONTINUE","STOP")or not isinstance(U,torch.Tensor)or U.ndim!=2 or old.shape!=U.shape or U.dtype!=torch.float32 or old.dtype!=torch.float32 or U.device.type!="cpu"or old.device.type!="cpu" or not math.isfinite(alpha)or alpha<=0 or not torch.isfinite(U).all()or not torch.isfinite(old).all()or bool((old.abs()>2.).any())):raise ValueError("invalid isolated writer geometry")
 if mode in("onset_matched","eos_matched"):
  if type(cap)not in(int,float)or not math.isfinite(cap)or not 1e-4<=cap<=.05:raise ValueError("invalid prospective matched norm cap")
 elif cap is not None:raise ValueError("cap only in matched arms")
 admitted=(mode=="stock_observe"or mode=="content_only"and role!="STOP"or mode=="onset_matched"and role=="ONSET"or mode=="eos_matched"and role=="STOP")
 raw=float(U.double().norm())*alpha
 scale=1. if admitted else 0.
 if admitted and mode in("onset_matched","eos_matched"):scale=min(1.,cap/max(raw,1e-300))
 out=U if scale==1. else torch.zeros_like(U)if scale==0. else U*scale
 req=float(out.double().norm())*alpha
 expected=old.clone().add_(out.to(old),alpha=alpha).clamp_(-2.,2.)
 tol=1e-5+(.002*cap if cap is not None else 0.)
 if req>raw+tol:raise RuntimeError("local writer amplification")
 if cap is not None and admitted and req>cap+tol:raise RuntimeError("prospective cap exceeded")
 return out,expected,{"mode":mode,"role":role,"admitted":admitted,"raw_applied_norm":raw,"requested_applied_norm":req,"scale":scale,"cap":cap,"tol":tol,"raw_sufficient":(admitted and raw>=cap)if cap is not None else None,"direction_sha":sha(out),"raw_direction_sha":sha(U)}
def compile_writer(scope):
 from ziwago.cortex.spiking_language import SpikingLanguageLoop
 from ziwago.organism.trainer_handoff import runtime_source_sha256
 require(runtime_source_sha256()==RUNTIME,"exact current runtime")
 f=SpikingLanguageLoop._learn_token;s=textwrap.dedent(inspect.getsource(f))
 require(hashlib.sha256(s.encode()).hexdigest()==SOURCE_SHA,"unreviewed native local writer")
 pre="mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)"
 before="mesh_vector_encoder_before = self.mesh_vector_encoder.clone()"
 after="mesh_vector_encoder_applied_delta_norm = float("
 require(s.count(pre)==s.count(before)==s.count(after)==1,"native source seam identity")
 lines=s.splitlines(keepends=True)
 ip=next(i for i,v in enumerate(lines)if pre in v);ia=next(i for i,v in enumerate(lines)if after in v)
 pfx=lines[ip][:len(lines[ip])-len(lines[ip].lstrip())];afx=lines[ia][:len(lines[ia])-len(lines[ia].lstrip())]
 # Preserve exact native add_, alpha, clamp_, all other writer and W order.
 lines.insert(ia,afx+"if not freeze_representation:\n"+afx+"    _position_scope.observed(self, cortical_out, target_token, mesh_vector_encoder_before, self.mesh_vector_encoder, mod)\n")
 lines.insert(ip+1,pfx+"if not freeze_representation:\n"+pfx+"    mesh_vector_encoder_update = _position_scope.proposed(self, cortical_out, target_token, mesh_vector_encoder_update, mod)\n")
 patched="".join(lines)
 # Structural invariant: deleting only the inserted lines must reproduce exact source AST.
 original=ast.parse(s);new=ast.parse(patched)
 body=new.body[0];removed=0
 for node in ast.walk(body):
  for key in ("body","orelse","finalbody"):
   v=getattr(node,key,None)
   if type(v)is not list:continue
   keep=[]
   for child in v:
    if isinstance(child,ast.If)and len(child.body)==1:
     expr=child.body[0]
     call=expr.value if isinstance(expr,(ast.Assign,ast.Expr))else None
     if isinstance(call,ast.Call)and isinstance(call.func,ast.Attribute)and isinstance(call.func.value,ast.Name)and call.func.value.id=="_position_scope":
      removed+=1;continue
    keep.append(child)
   setattr(node,key,keep)
 require(removed==2 and ast.dump(new,include_attributes=False)==ast.dump(original,include_attributes=False),"unexpected cloned writer edits")
 ns=dict(f.__globals__,_position_scope=scope)
 exec(compile(patched,"<exact-W25-position-component>","exec"),ns)
 return ns[f.__name__],hashlib.sha256(patched.encode()).hexdigest()
class PositionScope:
 """Only bound current owner teacher calls; full caller rollback required on any error.
 No generic public callback, no source changes, no inference hooks."""
 def __init__(self,loop,mode,cap=None,eos=EOS):
  require(mode in MODES and eos==EOS and type(eos)is int,"scope mode/EOS")
  if mode in("onset_matched","eos_matched"):require(type(cap)in(int,float)and 1e-4<=cap<=.05 and math.isfinite(cap),"scope cap")
  else:require(cap is None,"unexpected cap")
  self.loop=loop;self.mode=mode;self.cap=cap;self.eos=eos;self.active=False;self.current=None;self.rows=[];self.thread=None;self.expected=None;self.record=None;self.patched_sha=None
 def __enter__(self):
  from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit
  require(not self.active and self.current is None and "_learn_token" not in vars(self.loop)and getattr(self.loop._learn_token,"__func__",None)is SpikingLanguageLoop._learn_token,"unknown existing instance writer")
  require_quiescent_prediction_credit(self.loop,"position writer scope install")
  require(self.loop.learning_enabled and self.loop.mode=="normal"and self.loop.representation_updates_enabled and self.loop.projector_updates_enabled,"native active writer and credit")
  f,self.patched_sha=compile_writer(self)
  self.loop._learn_token=types.MethodType(f,self.loop);self.bound=self.loop._learn_token;self.active=True;self.thread=threading.get_ident()
  return self
 def __exit__(self,etype,exc,tb):
  require(self.active and self.thread==threading.get_ident()and self.loop._learn_token is self.bound,"writer scope changed")
  delattr(self.loop,"_learn_token");self.active=False;self.current=None;self.expected=None;self.record=None
  return False
 @contextlib.contextmanager
 def teacher(self,out,target,position,lesson_id,mod):
  # Called by explicit same lesson native trainer wrapper before original loop.learn.
  require(self.active and self.thread==threading.get_ident()and self.current is None and type(lesson_id)is str and lesson_id,"nested/foreign writer")
  role=pos_role(position,target,getattr(out,"language_onset",None),self.eos)
  frames=tuple(getattr(out,"zone_event_frames",()))
  require(frames and all(type(f.tick_id)is int for f in frames)and all(b.tick_id>a.tick_id for a,b in zip(frames,frames[1:])),"actual ordered physical event frames")
  require(type(mod)in(int,float)and math.isfinite(mod)and mod>0,"actual teacher modulation")
  old=self.loop.mesh_vector_encoder
  require(torch.isfinite(old).all()and bool((old.abs()<=2.).all())and self.loop.representation_updates_enabled and self.loop.projector_updates_enabled,"prewriter native matrix/credit")
  self.current={"out":out,"target":target,"position":position,"role":role,"lesson_id":lesson_id,"ticks":tuple(f.tick_id for f in frames),"mod":min(2.5,max(0.,float(mod))),"before_sha":sha(old),"w_before":sha(self.loop.w_projector),"updates_before":self.loop.total_updates,"writer":False,"result":False}
  try:
   yield self
   require(self.current["result"],"actual native teacher result missing")
  finally:
   self.current=None;self.expected=None;self.record=None
 def bound_call(self,loop,out,target,mod):
  c=self.current
  require(self.active and self.thread==threading.get_ident()and loop is self.loop and c is not None and out is c["out"]and type(target)is int and target==c["target"]and float(mod)==c["mod"]and not c["writer"],"unbound native local writer")
  return c
 def proposed(self,loop,out,target,U,mod):
  c=self.bound_call(loop,out,target,mod)
  require(sha(loop.mesh_vector_encoder)==c["before_sha"],"prewriter matrix changed")
  alpha=loop.learning_rate*.1*mod
  y,self.expected,self.record=direction(U,loop.mesh_vector_encoder,alpha,c["role"],self.mode,self.cap)
  c["writer"]=True
  return y
 def observed(self,loop,out,target,before,after,mod):
  c=self.current
  require(self.active and self.thread==threading.get_ident()and loop is self.loop and c is not None and out is c["out"]and type(target)is int and target==c["target"]and float(mod)==c["mod"]and c["writer"]and self.record is not None,"unbound native writer receipt")
  require(sha(before)==c["before_sha"]and torch.equal(after,self.expected),"actual rounded add/clamp mismatch")
  r=self.record;r.update(actual_applied_norm=float((after.double()-before.double()).norm()),matrix_before=c["before_sha"],matrix_after=sha(after),clamp_mirror=True)
  if not r["admitted"]:require(r["actual_applied_norm"]==0 and r["matrix_before"]==r["matrix_after"],"gated writer mutated")
 def result(self,r):
  c=self.current
  require(c is not None and not c["result"],"duplicate native teacher result")
  scored=r.get("loss_status")=="scored"
  require(bool(r.get("updated"))==scored and self.loop.total_updates-c["updates_before"]==int(scored),"native writer update count")
  if scored:
   require(c["writer"]and self.record is not None and "actual_applied_norm"in self.record,"missing actual local writer")
   rec=dict(self.record)
   require(abs(float(r["mesh_vector_encoder_applied_delta_norm"])-rec["actual_applied_norm"])<=1e-5,"actual writer norm receipt mismatch")
  else:
   require(not c["writer"]and sha(self.loop.mesh_vector_encoder)==c["before_sha"]and sha(self.loop.w_projector)==c["w_before"],"eventless updated writer")
   rec={"mode":self.mode,"role":c["role"],"admitted":False,"raw_applied_norm":0.,"requested_applied_norm":0.,"actual_applied_norm":0.,"matrix_before":c["before_sha"],"matrix_after":c["before_sha"],"cap":self.cap}
  rec.update(lesson_id=c["lesson_id"],position=c["position"],target=c["target"],onset=c["position"]==0,ticks=c["ticks"],scored=scored,loss_status=r.get("loss_status"),w_before=c["w_before"],w_after=sha(self.loop.w_projector),w_applied=float(r.get("readout_applied_delta_norm",0.)),temporal_applied=float(r.get("temporal_encoder_applied_delta_norm",0.)),mesh_applied=float(r.get("mesh_update_norm",0.)))
  if scored:require(rec["w_applied"]>=0 and math.isfinite(rec["w_applied"]),"native W credit receipt")
  c["result"]=True;self.rows.append(rec)
def matched_onset_eos(onset,eos,lesson_ids,cap):
 # Strict controlled direct comparison only; no retrospective equalization or dropped lessons.
 tol=1e-5+.002*cap
 result=[]
 for arm,role in ((onset,"ONSET"),(eos,"STOP")):
  actual={}
  for r in arm:
   if r["role"]==role:
    key=r["lesson_id"];require(key not in actual,"duplicate admitted position");actual[key]=r
  if set(actual)!=set(lesson_ids):return {"matched":False,"reason":"missing eligible lesson"}
  result.append(actual)
 for key in lesson_ids:
  a,b=result[0][key],result[1][key]
  for r in(a,b):
   if not (r["scored"]and r["admitted"]and r["raw_sufficient"]and r["w_applied"]>0 and abs(r["requested_applied_norm"]-cap)<=tol and abs(r["actual_applied_norm"]-cap)<=tol):return {"matched":False,"reason":"native event/norm/W credit not matched","lesson":key}
  if abs(a["actual_applied_norm"]-b["actual_applied_norm"])>tol:return {"matched":False,"reason":"realized pair budget difference","lesson":key}
 return {"matched":True,"lessons":len(lesson_ids),"cap":cap,"tol":tol,"onset_total":sum(result[0][k]["actual_applied_norm"]for k in lesson_ids),"eos_total":sum(result[1][k]["actual_applied_norm"]for k in lesson_ids)}
def selftest():
 import json
 U=torch.ones(8,4,dtype=torch.float32)*.1;w=torch.zeros_like(U);checks=0
 for role in("ONSET","CONTINUE","STOP"):
  for mode in MODES:
   cap=.001 if mode in("onset_matched","eos_matched")else None
   y,p,r=direction(U,w,.01,role,mode,cap)
   require(torch.equal(w,torch.zeros_like(w))and torch.equal(p,w.clone().add_(y,alpha=.01).clamp_(-2,2)),"pure native arithmetic")
   if mode in("onset_matched","eos_matched")and r["admitted"]:require(abs(float(p.double().norm())-cap)<=1e-5,"matched requested norm")
   if not r["admitted"]:require(torch.equal(p,w),"zero writer")
   checks+=1
 for args in((True,1,True,EOS),(0,EOS,True,EOS),(1,3,True,EOS),(0,1,False,EOS)):
  try:pos_role(*args)
  except ValueError:checks+=1
  else:raise AssertionError("invalid role")
 for x in (torch.ones_like(U)*3,torch.ones_like(U)*float("nan")):
  try:direction(U,x,.01,"ONSET","stock_observe")
  except ValueError:checks+=1
  else:raise AssertionError("invalid matrix")
 print(json.dumps({"selftest":"PASS","checks":checks,"native_owner":False}))
if __name__=="__main__":selftest()
