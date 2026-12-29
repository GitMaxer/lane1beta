"""Current observed context coordinate only; exact norm-preserving quaternion rotation."""
import contextlib,inspect,types,math,hashlib
import torch
import relation_token as rt
import relation_query as rq
CONTEXTS=('north archive','east archive','reserve archive')
ANGLE=.75
def mix(x,context,sham=False):
 rt.req(rt.valid(x)and context in CONTEXTS,'actual witnessed context only')
 i=0 if sham else CONTEXTS.index(context)
 a,b,c,d=x.reshape(-1,4).unbind(-1)
 y=((-b,a,-d,c),(-c,d,a,-b),(-d,-c,b,a))[i]
 J=torch.stack(y,-1).reshape_as(x)
 rt.req(abs(float(torch.dot(J,x)))<=2e-6*float(x.square().sum())and torch.allclose(J.norm(),x.norm(),atol=2e-6,rtol=2e-6),'orthogonal tangent')
 out=math.cos(ANGLE)*x+math.sin(ANGLE)*J
 rt.req(rt.valid(out)and torch.allclose(out.norm(),x.norm(),atol=2e-6,rtol=2e-6),'matched angular norm')
 return out,True
def clone(fn,namespace):
 f=inspect.unwrap(fn)
 out=types.FunctionType(f.__code__,dict(f.__globals__,**namespace),f.__name__,f.__defaults__,f.__closure__)
 out.__kwdefaults__=f.__kwdefaults__
 return contextlib.contextmanager(out)
class Token(rt.NativeTokenScope):
 def __init__(self,core,controller,mode,emit,geometry_mode):
  super().__init__(core,controller,mode,emit)
  rt.req(geometry_mode in ('orthogonal','orthogonal_sham')and mode in ('context','fact'),'matched geometry mode')
  self.geometry_mode=geometry_mode
 def scope(self):
  # Exact original NativeTokenScope.scope bytecode, original guard, physical receipt
  # and trace-withheld behavior; replace its lp reference only for actual mixing.
  rt.req(rt.sha_file(rt.__file__)=='3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5','exact shared token scope')
  class LPProxy:
   ANGLE=ANGLE
   def mix_native(_,x,residual,mode):
    f=self.frame;rt.req(f is not None and f.proposal is not None and f.proposal.context_residual64 is residual and mode=='context','actual current context/source proposal')
    context=f.proposal.context.identity
    # Reserve context can be independently witnessed but conflict/missing facts
    # remain without read authority. No relation truth consumed by rotation.
    y,applied=mix(x,context,self.geometry_mode=='orthogonal_sham')
    self.emit(dict(stage='blue_context_coordinate',source=f.source_id,pos=f.pos,context=context,coordinate=0 if self.geometry_mode=='orthogonal_sham'else CONTEXTS.index(context),angle=ANGLE,arm=self.geometry_mode,actual_input_sha=rt.data_sha256(x),transported_sha=rt.data_sha256(y),target_input=False))
    return y,applied
  return clone(rt.NativeTokenScope.scope,{'lp':LPProxy()})(self)
class Query(rq.RelationQuery):
 def __init__(self,core,writer,arm,emit,trace_mode='context'):
  super().__init__(core,writer,trace_mode,emit);self.arm=arm
 def scope(self,training=False):
  rt.req(rt.sha_file(rq.__file__)=='5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a','exact shared relation query scope')
  class RTProxy:
   def NativeTokenScope(_,core,controller,mode,emit):
    return Token(core,controller,mode,emit,self.arm)
  return clone(rq.RelationQuery.scope,{'rt':RTProxy()})(self,training=training)
