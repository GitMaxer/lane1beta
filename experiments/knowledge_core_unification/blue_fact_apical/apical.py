"""Experimental authorized learned fact onset cue; rotate source pole, never target."""
import contextlib,functools,math
import torch
import relation_token as rt
import relation_query as rq
from geometry import clone,CONTEXTS
from recovery_scope import RecoveryToken,RecoveryQuery
ANGLE=.35
def rotate(x,context,sham):
 rt.req(rt.valid(x)and context in CONTEXTS,'actual stable source pole/context')
 i=0 if sham else CONTEXTS.index(context)
 a,b,c,d=x.reshape(-1,4).unbind(-1)
 J=torch.stack(((-b,a,-d,c),(-c,d,a,-b),(-d,-c,b,a))[i],-1).reshape_as(x)
 y=math.cos(ANGLE)*x+math.sin(ANGLE)*J
 rt.req(rt.valid(y)and torch.allclose(x.norm(),y.norm(),atol=2e-6,rtol=2e-6),'matched angular norm')
 return y,i
class Token(RecoveryToken):
 def __init__(self,core,controller,mode,emit,arm):
  super().__init__(core,controller,mode,emit);self.arm=arm
  rt.req(mode=='fact'and arm in ('apical_context','apical_sham'),'actual qualified fact-only onset')
 @contextlib.contextmanager
 def scope(self):
  rt.req(rt.sha_file(rt.__file__)=='3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5','exact shared native scope')
  core=self.core();ro=core.dendritic_plateau_readout;pending=None
  with super().scope():
   old_cue=core._language_apical_cue;old_code=ro.apical_episode_code
   @functools.wraps(old_cue)
   def cue(ctx,pos):
    nonlocal pending
    original=old_cue(ctx,pos)
    if original is None or pos!=0:return original
    f=self._check(core);p=f.proposal
    rt.req(p is not None and f.prefix==() and f.pos==0 and ctx['trace_status']=='unique' and self.issued is ctx and pending is None,'actual current acquired source-only onset')
    row=ctx['pole_idx'];rt.req(torch.equal(original,ro.w_ca3_attractors[row]),'exact original native CA3 source cue')
    y,i=rotate(original,p.context.identity,self.arm=='apical_sham')
    pending=(f,rt.data_sha256(y));self.emit(dict(stage='blue_apical_rotation',arm=self.arm,source=f.source_id,context=p.context.identity,row=row,pos=0,coordinate=i,angle=ANGLE,original_source_pole_sha=rt.data_sha256(original),returned_cue_sha=pending[1],target_input=False))
    return y
   @functools.wraps(old_code)
   def code(x,*a,**kw):
    nonlocal pending
    if pending is not None:
     f,sha=pending;rt.req(self._check(core)is f and rt.data_sha256(x)==sha,'actual native SWR apical code received transformed cue')
     self.emit(dict(stage='blue_apical_consumed',arm=self.arm,source=f.source_id,pos=0,actual_cue_sha=sha,target_input=False));pending=None
    return old_code(x,*a,**kw)
   with rt.native_transport.temporary(core,'_language_apical_cue',cue),rt.native_transport.temporary(ro,'apical_episode_code',code):
    yield
   rt.req(pending is None,'native apical cue was not consumed')
class Query(rq.RelationQuery):
 def __init__(self,core,writer,arm,emit):
  super().__init__(core,writer,'fact',emit);self.arm=arm
 def scope(self,training=False):
  rt.req(rt.sha_file(rq.__file__)=='5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a','exact shared relation query scope')
  class RTProxy:
   def NativeTokenScope(_,core,controller,mode,emit):return Token(core,controller,mode,emit,self.arm)
  return clone(rq.RelationQuery.scope,{'rt':RTProxy()})(self,training=training)

class ContinuationQuery(RecoveryQuery):
 """Native fact trace only after an actual committed predecessor, never onset."""
 def fact_context(self,core,proposal,syntax_query,prefix,pos):
  rt.req(core is self.core and self.source_scope is not None and self.source_scope.validate_current(core,proposal),'current actual source before phase gate')
  if pos==0:
   rt.req(tuple(prefix)==(),'actual onset prefix')
   self.emit(dict(stage='blue_apical_phase_gate',source=proposal.cue.source_id,pos=pos,trace_withheld=True,target_input=False))
   return rt.no_trace('prospective_onset_fact_trace_withheld')
  return super().fact_context(core,proposal,syntax_query,prefix,pos)
