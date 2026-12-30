"""Experimental native relation observer: retain actual decoder suffix AND all physical windows.
No mutation of presentation, recovery policy, scores, scope/authority or output.
"""
import contextlib,inspect,textwrap,hashlib
import relation_token as rt
import relation_query as rq
from geometry import clone
from tools.probes.native_full_vocab_retention import observe_windows,verify_window_receipt
PIN='3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5'
def recovery_clone(overrides=None):
 rt.req(rt.sha_file(rt.__file__)==PIN,'exact shared relation token source')
 f=inspect.unwrap(rt.NativeTokenScope.scope);s=textwrap.dedent(inspect.getsource(f))
 old='with native_transport.temporary(core,"_transmit_temporal_vector",transmit):'
 new='with native_transport.temporary(core,"_transmit_temporal_vector",transmit),_observe_windows(core) as actual_windows:'
 check='req(frames and [z.tick_id for z in frames]==list(range(f.clock+1,end+1)),"actual token physical frames/clock")'
 qualified='visible,physical=_verify_windows(core,out,actual_windows,f.clock,end,kw.get("mesh_recovery_extra_windows",0))'
 record='physical_frame_ticks=[z.tick_id for z in frames]'
 record2='physical_frame_ticks=physical,decoder_frame_ticks=visible,actual_windows=actual_windows'
 rt.req(all(s.count(x)==1 for x in (old,check,record)),'exact observer seams')
 s=s.replace(old,new).replace(check,qualified).replace(record,record2)
 ns=dict(f.__globals__,_observe_windows=observe_windows,_verify_windows=verify_window_receipt,**(overrides or {}))
 exec(compile(s,'<exact shared relation token recovery observer>','exec'),ns)
 return ns['scope']
class RecoveryToken(rt.NativeTokenScope):
 def scope(self):return recovery_clone()(self)
class RecoveryQuery(rq.RelationQuery):
 def scope(self,training=False):
  rt.req(rt.sha_file(rq.__file__)=='5cdbc88b8f5d1bd9d4abaf84b7870bf6414f4eaf8d9c28143c39b46d34ab258a','exact shared query scope')
  class RTProxy:NativeTokenScope=RecoveryToken
  return clone(rq.RelationQuery.scope,{'rt':RTProxy()})(self,training=training)
