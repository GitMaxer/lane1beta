"""Stable SOURCE anchor × witnessed context tangent; no teacher/trace in transport."""
import contextlib,math,torch
import relation_token as rt
import relation_query as rq
from geometry import clone,CONTEXTS
from recovery_scope import recovery_clone
ANGLE=.35
def tangent(x,v,angle=ANGLE):
 rt.req(rt.valid(x)and rt.valid(v),'actual source geometry')
 u=x/x.norm();t=v-torch.dot(v,u)*u
 if float(t.norm())<=1e-6:return x,False
 y=(math.cos(angle)*u+math.sin(angle)*t/t.norm())*x.norm()
 rt.req(rt.valid(y)and torch.allclose(y.norm(),x.norm(),atol=2e-6,rtol=2e-6),'matched angular norm')
 return y,True
def coordinate(anchor,context,sham):
 rt.req(rt.valid(anchor)and context in CONTEXTS,'current stable source anchor and witnessed context')
 i=0 if sham else CONTEXTS.index(context)
 a,b,c,d=anchor.reshape(-1,4).unbind(-1)
 y=((-b,a,-d,c),(-c,d,a,-b),(-d,-c,b,a))[i]
 return torch.stack(y,-1).reshape_as(anchor),i
class Token(rt.NativeTokenScope):
 def __init__(self,core,controller,mode,emit,arm):
  super().__init__(core,controller,mode,emit);self.arm=arm
  rt.req(arm in ('anchored','anchored_sham','lexical35') and mode in ('context','fact'),'explicit matched arm')
 def scope(self):
  rt.req(rt.sha_file(rt.__file__)=='3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5','exact shared token scope')
  class LPProxy:
   ANGLE=ANGLE
   def mix_native(_,x,residual,mode):
    f=self.frame;rt.req(f is not None and f.proposal is not None and f.proposal.context_residual64 is residual and mode=='context','actual current source proposal')
    context=f.proposal.context.identity
    v,i=(residual,None)if self.arm=='lexical35'else coordinate(f.proposal.anchor64,context,self.arm=='anchored_sham')
    y,applied=tangent(x,v)
    self.emit(dict(stage='blue_anchor_coordinate',source=f.source_id,pos=f.pos,context=context,coordinate=i,angle=ANGLE if applied else 0.,arm=self.arm,actual_input_sha=rt.data_sha256(x),tangent_source_sha=rt.data_sha256(v),anchor_sha=rt.data_sha256(f.proposal.anchor64),transported_sha=rt.data_sha256(y),target_input=False))
    return y,applied
  return recovery_clone({'lp':LPProxy()})(self)
class Query(rq.RelationQuery):
 def __init__(self,core,writer,arm,emit,trace_mode='fact'):
  super().__init__(core,writer,trace_mode,emit);self.arm=arm
 def scope(self,training=False):
  rt.req(rt.sha_file(rq.__file__)=='5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a','exact shared relation query scope')
  class RTProxy:
   def NativeTokenScope(_,core,controller,mode,emit):
    return Token(core,controller,mode,emit,self.arm)
  return clone(rq.RelationQuery.scope,{'rt':RTProxy()})(self,training=training)
