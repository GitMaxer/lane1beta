"""Opt-in read-only one-current-native-tick feedback recorder.
Never called automatically. Caller owns native snapshot/rollback/commit,
same current owner root and learning freeze. No raw weights returned.
"""
from contextlib import ExitStack
from inspect import signature
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y567.edge_g import require,digest,fingerprint
from experiments.knowledge_core_unification.yellow.y567.feedback import capture_feedback,verify_current,observe_pre
from experiments.knowledge_core_unification.yellow.y567.transport import verify_feedback_transport

def arr(x):
 require(torch.is_tensor(x) and x.device.type=='cpu' and x.dtype==torch.float32 and x.layout==torch.strided,'instrumentation supports actual CPU FP32 native tick only')
 return x.detach().contiguous().numpy().copy()

def capture_one(cortex,graph,scope,h,pre_chemistry,fn,*,evidence_kind='native_instrumented'):
 """fn invokes exactly one already-authorized current cortex tick (e.g.
 owner.life.tick under native exact preview). This function makes no
 native action choice and changes no connector output/gains/weights.
 Raw actual previous events/connector vectors captured locally, compact
 verified transport returned, signed weights retained only as live pins.
 Native MoE expected step/route/previous/column calls; fail closed if
 missing/duplicate/changed.
 """
 scope.validate(graph,h);verify_current(graph,cortex);n=graph.zones;p=graph.population
 seen=dict(step=0,previous=None,last=None,route=None,route_pin=None,broadcast=None,reads=[],targets=[])
 with ExitStack() as st:
  original=cortex.step
  def step(*a,**kw):
   require(seen['step']==0,'one actual cortical tick only');seen['step']+=1
   args=signature(original).bind(*a,**kw);args.apply_defaults();v=args.arguments
   ctx=v.get('organism_context');require(v.get('learn') is False or isinstance(ctx,dict) and ctx.get('learning_enabled') is False,'read-only frozen connector recorder')
   bc=v.get('broadcast');seen['broadcast']=None if bc is None else arr(bc).reshape(1,p)
   return original(*a,**kw)
  st.enter_context(scoped(cortex,'step',step))
  prev0=cortex._previous_tick_col_spikes
  def previous(*a,**kw):
   require(seen['previous'] is None and int(cortex.global_clock_tick)==scope.tick,'actual current native previous-event call')
   seen['last']=[int(cortex.column_last_active_tick[z]) for z in range(n)]
   r=prev0(*a,**kw);seen['previous']=[arr(r[z]) for z in range(n)];return r
  st.enter_context(scoped(cortex,'_previous_tick_col_spikes',previous))
  route0=cortex.route_top_k_columns
  def router(*a,**kw):
   require(seen['route'] is None and seen['previous'] is not None,'actual native router follows previous snapshot')
   require('previous_col_spikes' in kw,'actual route previous events')
   for z in range(n):require(fingerprint(arr(kw['previous_col_spikes'][z]))==fingerprint(seen['previous'][z]),'actual router previous event identity')
   v,w=route0(*a,**kw);seen['route']=tuple(map(int,v))
   inp=a[0] if a else kw['x_in'];seen['route_pin']=digest([fingerprint(arr(inp)),seen['route'],fingerprint(arr(w))]);return v,w
  st.enter_context(scoped(cortex,'route_top_k_columns',router))
  for edge in graph.edges:
   c=cortex.inter_column_32x32[edge.identity];call=c.forward
   def forward(*a,_e=edge,_c=c,_call=call,**kw):
    require(seen['route'] is not None and _e.target in seen['route'],'actual connector current target active')
    inp=a[0] if a else kw['x_pre'];src=arr(inp)
    ip=fingerprint(_c.col_indices.detach().cpu().contiguous().numpy());wp=fingerprint(arr(_c.block_weights))
    require(ip==_e.index_sha and wp==_e.weight_sha,'actual current connector map/signed-weight pin')
    y=_call(*a,**kw);out=arr(y)
    require(fingerprint(arr(_c.block_weights))==wp,'connector forward changed learned weights')
    seen['reads'].append(dict(edge=_e.identity,tick=scope.tick,root_sha=scope.root_sha,index_sha=ip,weight_sha=wp,source_event=src,output=out))
    return y
   st.enter_context(scoped(c,'forward',forward))
  for z,col in enumerate(cortex.columns):
   call=col.step
   def column(*a,_z=z,_call=call,**kw):
    require(seen['route'] is not None and _z in seen['route'],'actual native target call')
    args=signature(_call).bind(*a,**kw);args.apply_defaults();x=arr(args.arguments['x_fb'])
    seen['targets'].append(dict(target=_z,actual_x_fb=x))
    return _call(*a,**kw)
   st.enter_context(scoped(col,'step',column))
  native_out=fn()
 require(seen['step']==1 and seen['previous'] is not None and seen['route'] is not None and [r['target'] for r in seen['targets']]==list(seen['route']) and int(cortex.global_clock_tick)==scope.tick,'complete exactly one actual current native connector recorder')
 verify_current(graph,cortex)
 obs=observe_pre(scope,graph,h,seen['previous'],seen['last'],seen['route'],pre_chemistry,seen['route_pin'])
 # The native pre-workspace sum is reconstructed from actual captured
 # connector outputs in read order, then proven against the actual target
 # call x_fb with the separately captured native broadcast argument.
 for r in seen['targets']:
  a=torch.zeros((1,p),dtype=torch.float32)
  for v in seen['reads']:
   if v['edge'][1]==r['target']:a=a+torch.from_numpy(v['output'].copy())
  r.update(connector_sum=a.numpy(),workspace=seen['broadcast'])
 receipt=verify_feedback_transport(graph,scope,h,obs,seen['reads'],seen['targets'],evidence_kind=evidence_kind)
 # Actual raw arrays remain private local instrumentation, compact receipt
 # only returned. This recorder does not authorize or modify native edge g.
 return native_out,dict(observation=obs,transport=receipt,connector_sum_scope='ordered_reconstructed_from_actual_forward_outputs_checked_against_actual_x_fb',physical_authority=False)
