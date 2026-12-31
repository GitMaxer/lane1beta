"""Detached native relation token-credit seam reference, no owner or hook activation.
No target ID, teacher inventory, response lookup, or external W. Only current
actual source proposal, actual committed prefix, actual native Mesh input.
"""
from dataclasses import dataclass
import contextlib,functools,hashlib,inspect,math,os,threading,weakref
from pathlib import Path
import torch
from torch.nn import functional as F
import transport as native_transport
from ziwago.organism.trainer_handoff import data_sha256
FLAT_SHA="65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30"
TRANSPORT_SHA="7bf48892de01525adb5304162f1186011d359a585536b42b12d3fa2d29c5908d"
MODES=("off","context","sham","fact")
def req(x,m):
 if not x:raise RuntimeError(m)
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def valid(t):
 return isinstance(t,torch.Tensor)and t.dtype==torch.float32 and t.device.type=="cpu"and t.shape==(64,)and bool(torch.isfinite(t).all())and float(t.norm())>1e-8
def tokens(x):
 req(type(x) in (tuple,list)and len(x)<=4096 and all(type(t)is int and 0<=t<50257 for t in x),"actual committed native BPE")
 return tuple(x)
def prefix_gate(trace,prefix,pos):
 """Exact actual committed prefix only. No target choice or inferred missing prefix."""
 if type(pos)is not int or pos<0:return False
 try:tr=tokens(trace);pr=tokens(prefix)
 except RuntimeError:return False
 return len(pr)==pos and pos<len(tr)and pr==tr[:pos]
def no_trace(reason):
 return dict(pole_idx=None,resonance=0.,trace=[],trace_status="no_authority",reason=reason)
@dataclass(frozen=True,eq=False)
class TokenFrame:
 q:torch.Tensor
 q_sha:str
 prefix:tuple
 pos:int
 proposal:object
 source_id:str|None
 clock:int
class NativeTokenScope:
 """Candidate-only private harness seam; controller/source scope and fact reader
 are supplied by separately source-qualified experimental integration. Never
 authorizes a live write, no mutable/default changes outside exact hook scope.
 The actual root integration must additionally pin exact controller and trace
 reader source. The controller's selected proposal is candidate only; this
 class does not authenticate external facts.
 """
 def __init__(self,core,controller,mode,emit):
  req(mode in MODES,"explicit relation experiment mode")
  req(sha_file(inspect.getsourcefile(type(core)))==FLAT_SHA and sha_file(native_transport.__file__)==TRANSPORT_SHA,"exact native token/transport source")
  self.core=weakref.ref(core);self.controller=controller;self.mode=mode;self.emit=emit
  self.pid=os.getpid();self.tid=threading.get_ident();self.active=False;self.frame=None;self.issued=None
 def _owner(self,core):
  req(self.core()is core and os.getpid()==self.pid and threading.get_ident()==self.tid and self.active,"expired/foreign token scope")
 def _current(self,core,q):
  scope=getattr(self.controller,"source_scope",None)
  if scope is None:return None
  p=scope.resolve_selected(core,q)
  if p is None:return None
  req(scope.validate_current(core,p) and p.authority is False and p.execution_permitted is False and valid(p.context_residual64),"unqualified current source-only proposal")
  return p
 def _check(self,core):
  self._owner(core);f=self.frame;req(f is not None and data_sha256(f.q)==f.q_sha,"actual query changed during native token")
  p=self._current(core,f.q)
  req(p is f.proposal,"source scope changed during native token")
  return f
 @contextlib.contextmanager
 def scope(self):
  core=self.core();req(core is not None and not self.active,"single synchronous token scope")
  old_components=core._language_token_components
  old_apical=core._language_apical_context
  old_cue=core._language_apical_cue
  self.active=True
  @functools.wraps(old_apical)
  def apical(syntax_query):
   f=self._check(core);req(self.issued is None and valid(syntax_query),"actual unique native apical query")
   # All arms except fact withhold episode trace and keep other native
   # physiological channels unchanged. This is not a decoder score ablation.
   if not bool(getattr(core,"apical_feedback_enabled",False)):
    ctx=None
   elif self.mode!="fact" or f.proposal is None:
    ctx=no_trace("context_only_or_unqualified_source")
   else:
    # Private exact integration seam (must be source-pinned and review before
    # native execution). Reader must check current independent fact permit and
    # actual acquired native trace, current row/lease, and actual syntax q.
    ctx=self.controller.fact_context(core,f.proposal,syntax_query,f.prefix,f.pos)
    req(type(ctx)is dict,"typed fact trace receipt")
    if ctx.get("trace_status")=="unique" and not prefix_gate(ctx.get("trace"),f.prefix,f.pos):
     ctx=no_trace("actual_committed_prefix_mismatch")
   self.issued=ctx if ctx is not None else False
   self.emit(dict(stage="relation_apical",mode=self.mode,source=f.source_id,pos=f.pos,prefix=list(f.prefix),syntax_sha=data_sha256(syntax_query),row=ctx.get("pole_idx")if ctx else None,trace_status=ctx.get("trace_status")if ctx else "disabled",trace_length=len(ctx.get("trace",[]))if ctx else 0,trace_sha=data_sha256(ctx["trace"])if ctx and ctx.get("trace")else None,reason=ctx.get("reason")if ctx else None,onset_target_injected=False))
   return ctx
  @functools.wraps(old_cue)
  def cue(ctx,pos):
   f=self._check(core);req(ctx is self.issued and pos==f.pos,"actual exact apical context/position join")
   out=old_cue(ctx,pos)
   if out is not None:
    req(valid(out)and ctx.get("trace_status")=="unique"and prefix_gate(ctx["trace"],f.prefix,pos),"unqualified learned trace cue")
    if pos==0:
     row=ctx["pole_idx"];ro=core.dendritic_plateau_readout
     req(type(row)is int and 0<=row<len(ro.w_ca3_attractors)and torch.equal(out,ro.w_ca3_attractors[row]),"onset cue must equal actual stored CA3 pole, never response sensory")
   self.emit(dict(stage="relation_apical_cue",mode=self.mode,source=f.source_id,pos=pos,cue_sha=data_sha256(out)if out is not None else None,onset_source_pole_only=bool(pos==0 and out is not None),committed_predecessor_only=bool(pos>0 and out is not None)))
   return out
  @functools.wraps(old_components)
  def components(q_vec,prefix,pos,*args,**kw):
   self._owner(core);req(self.frame is None and valid(q_vec) and type(pos)is int and pos>=0,"actual single native token frame")
   pr=tokens(prefix);req(len(pr)==pos,"native committed prefix position")
   p=self._current(core,q_vec)
   sid=p.cue.source_id if p is not None else None
   f=TokenFrame(q_vec,data_sha256(q_vec),pr,pos,p,sid,int(core.chemistry.tick));self.frame=f;self.issued=None
   old_transmit=core._transmit_temporal_vector;calls=0
   def transmit(x):
    nonlocal calls
    calls+=1;req(calls==1 and valid(x),"exact one native Mesh transmission")
    self._check(core);y=x;applied=False
    if p is not None and self.mode!="off":
     y,applied=native_transport.mix_native(x,p.context_residual64,"sham"if self.mode=="sham"else"context")
    encoded=old_transmit(y)
    self._check(core)
    self.emit(dict(stage="relation_token_transport",mode=self.mode,source=sid,pos=pos,prefix=list(pr),clock_before=f.clock,source_proposal=p is not None,source_authority=False,applied=applied,native_mesh_sha=data_sha256(x),transported_mesh_sha=data_sha256(y),actual_transmitted_sha=data_sha256(encoded),context_sha=data_sha256(p.context_residual64)if p is not None else None,angle=native_transport.ANGLE if applied else 0.,target_input=False))
    return encoded
   try:
    with native_transport.temporary(core,"_transmit_temporal_vector",transmit):
     result=old_components(q_vec,prefix,pos,*args,**kw)
    req(calls==1,"native token transmission missing")
    return result
   finally:self.frame=None;self.issued=None
  try:
   with native_transport.temporary(core,"_language_apical_context",apical),native_transport.temporary(core,"_language_apical_cue",cue),native_transport.temporary(core,"_language_token_components",components):
    yield
  finally:self.active=False;self.frame=None;self.issued=None

if __name__=="__main__":
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 from types import SimpleNamespace
 import itertools
 assert sha_file(inspect.getsourcefile(Flat))==FLAT_SHA
 # Actual native cue method, detached fake diagnostic readout only.
 pole=F.normalize(torch.arange(1,65,dtype=torch.float32),dim=0)
 calls=[]
 class Fixture:
  dendritic_plateau_readout=SimpleNamespace(w_ca3_attractors=pole.unsqueeze(0))
  def get_vec64(self,t):
   calls.append(t);return torch.roll(pole,t%64)
 core=Fixture()
 contexts=[dict(pole_idx=0,trace=[101,50256],trace_status="unique"),dict(pole_idx=0,trace=[205,50256],trace_status="unique")]
 for ctx in contexts:
  assert prefix_gate(ctx['trace'],[],0)
  assert torch.equal(Flat._language_apical_cue(core,ctx,0),pole)
 assert not calls,"native onset unexpectedly accesses target sensory"
 for ctx in contexts:
  target=ctx["trace"][0]
  assert prefix_gate(ctx['trace'],[target],1)and not prefix_gate(ctx['trace'],[99],1)
  assert not prefix_gate(ctx['trace'],[target,50256],2)
  assert torch.equal(Flat._language_apical_cue(core,ctx,1),torch.roll(pole,target%64))
 assert calls==[101,205]
 for malformed in (None,False,[-1],[50257],[True],[1.0],torch.tensor([1]),"1"):
  assert not prefix_gate(malformed,[],0)
 assert not prefix_gate([1,50256],[1],0) and not prefix_gate([1,50256],[],1)
 assert Flat._language_apical_cue(core,no_trace("test"),0)is None
 # Pinned real native transport primitive with actual sensory-like vectors.
 a=F.normalize(torch.arange(64,dtype=torch.float32)+1,dim=0)
 b=F.normalize(a.roll(13),dim=0);c=F.normalize(a.roll(21),dim=0)
 x,ok=native_transport.mix_native(a,b,"context");y,ok2=native_transport.mix_native(a,c,"context")
 s1,k1=native_transport.mix_native(a,b,"sham");s2,k2=native_transport.mix_native(a,c,"sham")
 assert ok and ok2 and k1 and k2 and not torch.equal(x,y) and torch.equal(s1,s2)
 for v in (x,y,s1,s2):
  assert abs(float(v.norm())-float(a.norm()))<1e-6 and abs(float(F.normalize(v,dim=0)@a)-math.cos(native_transport.ANGLE))<2e-6
 # Verify actual source source call sites and outcome order from exact pinned Flat.
 src=inspect.getsource(Flat._language_token_components)
 assert src.count("self._transmit_temporal_vector(")==1
 assert src.index("self._language_apical_context(syntax_query)")<src.index("self._language_apical_cue(apical_ctx, pos)")<src.index("self._transmit_temporal_vector(mesh_state)")
 assert "return q_vec" in inspect.getsource(Flat._decoder_query)
 print("PASS actual pinned native cue pos0 same source pole (zero target sensory accesses); pos1 exact predecessor only guarded; prefix/shape negatives; fixed-angle context vs sham; exact actual component call order. No native owner.")
