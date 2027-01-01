"""Isolated explicit typed-current experimental executor. The actual current
D.step base is checked BEFORE applying the separately proven typed map;
all stock/local/Mesh/branch/tonic guards from Y593 retained. Not invoked by
existing SparseCodec/runtime; no production writes."""
from contextlib import ExitStack
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,predict
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame
from experiments.knowledge_core_unification.yellow.y451.event import branch_increment
from experiments.knowledge_core_unification.yellow.y485.online import deliver,unpack,digest
from experiments.knowledge_core_unification.yellow.y557.plan import verify,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety
from experiments.knowledge_core_unification.yellow.y387.local import arr
from experiments.knowledge_core_unification.yellow.y561.staged import pre_receipt,stock_receipt,verify_prepared,before_apply,after_apply,actual_local_group
from experiments.knowledge_core_unification.yellow.y584.resources import state as resource_state,install_load_observer,transition as resource_transition
from experiments.knowledge_core_unification.yellow.y584.run import call_pin,N,BASE
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import SparseCodec
from experiments.knowledge_core_unification.yellow.y623.authority import TypedBatchCodec
def execute_typed(core,q,m,cs,p,s,x,decision,scope,phase,counter,checkpoint,typed_proof,prepared=None,probe=False,pre_resource=None):
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns);life=core.life
 body(typed_proof);ts=typed_proof['typed_scope'];tz=ts['zone'];need(type(tz) is int and 0<=tz<N and type(cs[tz]) is TypedBatchCodec and all(type(c) is SparseCodec or c is None for z,c in enumerate(cs) if z!=tz) and typed_proof['typed_map_sha']==cs[tz].typed['sha'] and typed_proof['typed_plan_sha']==p.identity and cs[tz].typed['scope']==ts and (scope.owner_sha,scope.root_sha,scope.tick)==(ts['owner_sha'],ts['root_sha'],ts['tick']) and decision['mode']=='correct' and tuple(decision['subset'])==(tz,) and decision['targets'][tz]['sha']==typed_proof['expected_target_sha'],'explicit separate typed-current scope/target only; no old strongest-map bypass')
 assert verify(p) and len(cs)==N and p.source_pin==q.validate(m).source_pin and p.h_sha==q.validate(m).h_sha and digest(propose(p,s,tuple(decision['safe']),tuple(decision['subset']),decision['mode']))==digest(decision)
 for z,c in enumerate(cs):
  if c is None:assert p.map_pins[z] is None
  else:c.verify(trees[z]);assert p.map_pins[z]==c.map_sha and tuple(p.electrodes[z])==tuple(c.electrodes) and tuple(p.gains[z])==tuple(c.gains)
 assert scope.action_sha==decision['sha'] and scope.tick==decision['tick'] and scope.n_zones==N
 if prepared is not None:
  assert verify_prepared(prepared) and prepared['scope']==asdict(scope) and prepared['requested']==list(decision['subset']) and prepared['status']=='prepared_full_conditional'
 deliveries={};branches={};locals_={};stock_rows=[None]*N;after_rows=[None]*N
 st=clocks(core);assert st[0]==st[1]==decision['tick']-1 and resource_state(core)==pre_resource
 def dstep(z,tree,orig,c,*a,**kw):
  if c is None:
   assert not np.any(unpack(decision['targets'][z])>0)
   return orig(*a,**kw)
  assert z not in branches;c.verify(tree);q.validate(m)
  base=a[0] if a else kw['x_in'];ch=chemistry(core);assert ch['tick']==decision['tick']
  row=dict(raw_input=packed(base),prior_v=packed(tree.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core),chemistry=ch,tree_sha=c.tree_sha);branches[z]=row
  target=unpack(decision['targets'][z])
  if z==tz:
   # This is the ACTUAL original D.step input BEFORE adding the separately
   # named source stimulus; no inferred/cross-arm/later base can authorize.
   need(row['raw_input']['sha']==typed_proof['expected_base_sha'] and decision['targets'][z]['sha']==typed_proof['expected_target_sha'] and np.any(target>0),'actual same-current pre-application FP32 base pin or typed target changed; refuse')
   row.update(typed_current_map_sha=typed_proof['typed_map_sha'],typed_base_exact=True)
  if np.any(target>0) and not safety(ch)[z]:
   row['refused_current_chemistry']=True;o=orig(*a,**kw)
  else:
   dd=deliver(decision['targets'][z],base.detach().cpu().contiguous().numpy(),adjust=allocate,radius=16)
   if z==tz:need(dd['status']=='exact' and np.array_equal(unpack(dd['realized']),target),'explicit new typed nominal already exact at actual base, unchanged radius16')
   u=base.new_tensor(unpack(dd['configured']).copy()).reshape(base.shape);y=base+u;assert torch.equal(y-base,u)
   deliveries[z]=dd;o=orig(y,*a[1:],**kw) if a else orig(**dict(kw,x_in=y))
  row['branch_v']=packed(tree.branch_v);return o
 def pstep(z,pool,call,*a,**kw):
  assert z not in locals_;st=clocks(core);assert st[0]==st[1]==decision['tick']
  assert isinstance(a[3],torch.Tensor) and a[3].dtype==torch.float32 and a[3].device.type=='cpu','supported actual FP32 local tonic';ch=chemistry(core);dd=deliveries.get(z);positive=bool(z in decision['subset'] and dd is not None and dd['status']=='exact' and np.any(unpack(dd['realized'])>0))
  row=dict(tick=st,chemistry=ch,stock_tonic=packed(a[3]),pre=None,approval=None,after=None,positive_branch_witness=positive)
  # Snapshot of the *actual* local comparator before applying any proposed
  # tonic to this pool. A peer's earlier intervention may change it.
  if positive and (probe or prepared is not None):
   try:
    inp=digest([call_pin(a,kw),dd,branches[z]]);poolpin=data_sha256({k:v for k,v in vars(pool).items() if isinstance(v,torch.Tensor)})
    gap,slope,e,sp=predict(pool,a,kw)
    row['pre']=pre_receipt(scope,z,inp,poolpin,ch,gap,slope,e,sp)
   except ValueError as ex:row['comparator_refusal']=str(ex)
  applied=a[3]
  if prepared is not None and z in decision['subset']:
   approval=before_apply(prepared,scope,z,row['pre']);row['approval']=approval
   if approval['status']=='conditional_tonic_for_current_native_preview':
    applied=a[3].new_tensor(unpack(approval['tonic']).copy()).reshape(a[3].shape)
    o=call(*(*a[:3],applied,*a[4:]),**kw)
   else:o=call(*a,**kw)
  else:o=call(*a,**kw)
  assert applied.dtype==torch.float32 and o.v_s_pre_reset.dtype==torch.float32 and o.theta_eff.dtype==torch.float32,'supported actual FP32 local outputs';ag=arr(o.v_s_pre_reset)-arr(o.theta_eff);spike=arr(o.s)>0;u=arr(applied)
  row.update(native_s=packed(o.s),native_v_s_pre_reset=packed(o.v_s_pre_reset),native_theta_eff=packed(o.theta_eff),actual_tonic=packed(applied))
  if probe and row['pre'] is not None:
   stock_rows[z]=stock_receipt(row['pre'],u,spike,ag,positive_branch_witness=positive)
  if prepared is not None and row['approval'] is not None and row['approval']['status']=='conditional_tonic_for_current_native_preview':
   after=after_apply(prepared,row['approval'],u,spike,ag);after_rows[z]=after;row['after']=after
  # A missing/current-drifted zone always used original native stock tonic.
  if row['approval'] is None or row['approval']['status']!='conditional_tonic_for_current_native_preview':assert np.all(u==BASE),'unapproved tonic intervention'
  locals_[z]=row;return o
 try:
  with ExitStack() as inner:
   load_scope,load_witnesses=install_load_observer(core);inner.enter_context(load_scope)
   for z,col in enumerate(columns):
    pool=col.pyr;call=pool.step;tree=col.dendrite;orig=tree.step;c=cs[z]
    def pi(*a,_z=z,_p=pool,_call=call,**kw):return pstep(_z,_p,_call,*a,**kw)
    def di(*a,_z=z,_t=tree,_orig=orig,_c=c,**kw):return dstep(_z,_t,_orig,_c,*a,**kw)
    inner.enter_context(scoped(pool,'step',pi));inner.enter_context(scoped(tree,'step',di))
   o=life.tick(core,x,hippocampal_learning_override=False)
 except BaseException as ex:
  e=clocks(core);complete=e==(st[0]+1,st[1]+1)
  if complete:counter[phase]+=1
  checkpoint(dict(engineering_failure=type(ex).__name__+': '+str(ex),phase=phase,clock_before=st,clock_after=e,completed_current_tick=complete));raise
 end=clocks(core);assert end==(st[0]+1,st[1]+1);counter[phase]+=1
 ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==end[0] and len(load_witnesses)==1
 f=ff[0];resource=resource_transition(pre_resource,resource_state(core),load_witnesses[0],asdict(scope),f)
 sp=unpack(f['spikes']);assert set(locals_)==set(f['active'])
 for z,l in locals_.items():assert np.array_equal(unpack(l['native_s']),sp[z])
 ev=events(f,end[0],N,p.active_cap);measured=[];readback=[]
 group=actual_local_group(prepared,after_rows) if prepared is not None else None
 for z in range(N):
  dd=deliveries.get(z);row=branches.get(z);c=cs[z];raw=None
  if dd is not None and np.any(unpack(dd['realized'])>0):
   assert row is not None and c is not None and safety(row['chemistry'])[z] and z in locals_
   try:raw=branch_increment(trees[z],row)[list(c.actual_branches)].tolist()
   except ValueError as ex:row['readback_refusal']=str(ex)
  measured.append(raw)
  # Local verification is necessary for staged tonic but never sufficient.
  # The native actual same-column spike/Mesh and measured tree inverse
  # are independent Y557 physical conditions.
  readback.append(raw if ev[z] and (group is None or group['verified']) else None)
 ns,r=transition(p,s,decision,[deliveries.get(z) for z in range(N)],f,readback)
 charge=sum(((F(float(v))-F(float(BASE)))*256 for l in locals_.values() for v in unpack(l['actual_tonic']).ravel()),F(0));units=int(charge) if charge.denominator==1 else None
 if group is not None and group['verified']:assert units==group['actual_units']
 if prepared is None:assert units==0
 return ns,dict(receipt=r,branch_rows=[branches.get(z) for z in range(N)],local_rows=[locals_.get(z) for z in range(N)],measured_branch=measured,stock_rows=stock_rows,joint_local_group=group,actual_tonic_units=units,stage_sha=prepared['sha'] if prepared else None,resource=resource)
