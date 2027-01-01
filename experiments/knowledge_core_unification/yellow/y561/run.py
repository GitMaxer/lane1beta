"""Experimental native four-zone staged joint tonic pilot. Default-off.
Execute only after a fixed pilot seed/cap protocol is authorized. No real
speech, source h changes or raw model-weight archive.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from dataclasses import asdict
from contextlib import ExitStack
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin,predict
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import branch_increment
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import deliver,unpack,digest,pair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,verify_current,start,pending,choices,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,trial as stock_trial,stock_control,PROMPT
from experiments.knowledge_core_unification.yellow.y387.local import arr
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,pre_receipt,stock_receipt,prepare,verify_prepared,before_apply,after_apply,actual_local_group,exact_lazy

N=4
LL=tuple(LocalLimits() for _ in range(N))
BASE=1.5

def call_pin(a,kw):
 # Pins only; no raw model weight arrays are archived.
 def val(v):
  if isinstance(v,torch.Tensor):return dict(tensor_sha=data_sha256(v),shape=list(v.shape),dtype=str(v.dtype))
  if v is None or isinstance(v,(bool,int,float,str)):return v
  return dict(type=type(v).__name__,sha=data_sha256(v))
 return digest(dict(args=[val(v) for v in a],kwargs={k:val(v) for k,v in kw.items()}))

def joint_trial(core,q,m,g,cs,p,mode,counter,checkpoint,tick_units,cumulative_units):
 assert mode in ('correct','sham') and len(cs)==N and p.active_cap==2 and core.moe_cortex.top_k_active==2
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns)
 before=q.validate(m).payload;assert verify_current(q,m,g,trees,cs,p)
 baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);s=start(p,clock[0]);life=core.life
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));rows=[];terminal=None;spent=0;wall=time.perf_counter()
 def execute(decision,scope,phase,prepared=None,probe=False):
  assert scope.action_sha==decision['sha'] and scope.tick==decision['tick'] and scope.n_zones==N
  if prepared is not None:
   assert verify_prepared(prepared) and prepared['scope']==asdict(scope) and prepared['requested']==list(decision['subset']) and prepared['status']=='prepared_full_conditional'
  deliveries={};branches={};locals_={};stock_rows=[None]*N;after_rows=[None]*N
  st=clocks(core);assert st[0]==st[1]==decision['tick']-1
  def dstep(z,tree,orig,c,*a,**kw):
   if c is None:
    assert not np.any(unpack(decision['targets'][z])>0)
    return orig(*a,**kw)
   assert z not in branches;c.verify(tree);q.validate(m)
   base=a[0] if a else kw['x_in'];ch=chemistry(core);assert ch['tick']==decision['tick']
   row=dict(raw_input=packed(base),prior_v=packed(tree.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core),chemistry=ch,tree_sha=c.tree_sha);branches[z]=row
   target=unpack(decision['targets'][z])
   if np.any(target>0) and not safety(ch)[z]:
    row['refused_current_chemistry']=True;o=orig(*a,**kw)
   else:
    dd=deliver(decision['targets'][z],base.detach().cpu().contiguous().numpy(),adjust=allocate)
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
  with ExitStack() as inner:
   for z,col in enumerate(columns):
    pool=col.pyr;call=pool.step;tree=col.dendrite;orig=tree.step;c=cs[z]
    def pi(*a,_z=z,_p=pool,_call=call,**kw):return pstep(_z,_p,_call,*a,**kw)
    def di(*a,_z=z,_t=tree,_orig=orig,_c=c,**kw):return dstep(_z,_t,_orig,_c,*a,**kw)
    inner.enter_context(scoped(pool,'step',pi));inner.enter_context(scoped(tree,'step',di))
   o=life.tick(core,x,hippocampal_learning_override=False)
  end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];counter[phase]+=1
  f=ff[0];sp=unpack(f['spikes']);assert set(locals_)==set(f['active'])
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
  return ns,dict(receipt=r,branch_rows=[branches.get(z) for z in range(N)],local_rows=[locals_.get(z) for z in range(N)],measured_branch=measured,stock_rows=stock_rows,joint_local_group=group,actual_tonic_units=units,stage_sha=prepared['sha'] if prepared else None)
 try:
  for i in range(64):
   if s.status!='running':break
   limit=pending(p,s)
   if limit['terminal']:terminal=limit;break
   ch=chemistry(core);safe=safety(ch);assert ch['tick']==s.next_tick-1
   assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y561 current preview group')
   st=clocks(core);prepin=state_hash(core);prerng=rng_pin();snap=life.export_tick_snapshot(core);assert snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'}
   root=data_sha256(snap);candidates=[];shared=SharedLimits(tick_units,cumulative_units,spent,'local')
   def observe_action(d,phase,prepared=None,probe=False):
    scope=Scope(prepin,root,d['sha'],d['tick'],N,'observed_current')
    try:ns,raw=execute(d,scope,phase,prepared,probe)
    finally:life.restore_tick_snapshot(core,snap)
    restored=dict(snapshot_sha=data_sha256(life.export_tick_snapshot(core)),rng=rng_pin(),clock=clocks(core),same_life=core.life is life)
    receipt=dict(scope=asdict(scope),raw=raw,sha=digest(raw),restored=restored,physical_authority=False)
    checkpoint(dict(index=i,phase=phase,receipt=receipt,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root))
    assert restored==dict(snapshot_sha=root,rng=prerng,clock=st,same_life=True),'exact same-current native root rollback';return receipt
   # Native top2 shadow never authorizes positive branch delivery.
   shadow_d=propose(p,s,safe,(),mode);shadow=observe_action(shadow_d,'shadow')
   active=tuple(shadow['raw']['receipt']['frame']['active'])
   specs=[x for x in choices(p,s,safe) if set(x['subset'])<=set(active)]
   def evaluate(spec):
    ss=spec['subset'];d=propose(p,s,safe,ss,mode);stock=observe_action(d,'stock_probe',probe=True)
    assert tuple(stock['raw']['receipt']['frame']['active'])==active,'native top2 route changed during stock action probe'
    scope=Scope(**stock['scope']);prepared=prepare(scope,stock['raw']['stock_rows'],ss,LL,shared)
    c=dict(subset=ss,status='refused',stock_probe=stock,prepared=prepared,active_preview=None,execution_kind=None,raw=stock['raw'],sha=stock['sha'],cost_branch=(0,1),cost_tonic=0,physical_authority=False)
    if prepared['status']=='prepared_full_conditional':
     if prepared['joint']['selected_units']==0:
      # Zero action, actual stock output already observed. No duplicate preview.
      candidate=stock;c['execution_kind']='stock'
     else:
      candidate=observe_action(d,'active_preview',prepared=prepared);c['active_preview']=candidate;c['execution_kind']='joint'
      assert tuple(candidate['raw']['receipt']['frame']['active'])==active,'native top2 route changed during staged active action'
     raw=candidate['raw'];rec=raw['receipt'];local_ok=(raw['joint_local_group']['verified'] if c['execution_kind']=='joint' else True)
     ok=local_ok and all(rec['qualified'][z] for z in ss) and raw['actual_tonic_units']==prepared['joint']['selected_units']
     mass=sum((F(*v['mass']) for v in rec['deliveries'] if v is not None),F(0));c.update(status='qualified' if ok else 'refused',raw=raw,sha=candidate['sha'],cost_branch=pair(mass),cost_tonic=raw['actual_tonic_units'])
    candidates.append(c);checkpoint(dict(index=i,staged_candidate=c));return c
   chosen,proof=exact_lazy(specs,evaluate)
   assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y561 full group before actual commit')
   group=dict(sha=state_hash(core),weight=learned(core),rng=rng_pin(),clock=clocks(core),snapshot_sha=data_sha256(life.export_tick_snapshot(core)),source_unchanged=q.validate(m).payload==before,same_life=core.life is life)
   checkpoint(dict(index=i,full_group=group))
   assert group==dict(sha=prepin,weight=wt,rng=prerng,clock=st,snapshot_sha=root,source_unchanged=True,same_life=True),'full owner boundary before actual'
   group_scope=dict(native_snapshot_contract='integrated.native_tick_snapshot.v2',no_external_callback=True,quiescent_credit=True,root_per_candidate_count=1+len(candidates)+sum(c['active_preview'] is not None for c in candidates),full_per_candidate_count=0,intermediate_full_scope='not_fully_observed',full_group_boundary=True,physical_authority=False)
   d=propose(p,s,safe,chosen['subset'] if chosen else (),mode);scope=Scope(prepin,root,d['sha'],d['tick'],N,'observed_current')
   prepared=chosen['prepared'] if chosen and chosen['execution_kind']=='joint' else None;probe=bool(chosen and chosen['execution_kind']=='stock')
   ns,actual=execute(d,scope,'committed',prepared=prepared,probe=probe)
   row=dict(pre_chemistry=ch,safe=safe,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root,shadow=shadow,candidates=candidates,lazy=proof,group_verified=group,group_scope=group_scope,selected=chosen['subset'] if chosen else None,shared=asdict(shared),**actual);rows.append(row);checkpoint(dict(index=i,committed=row))
   assert tuple(actual['receipt']['frame']['active'])==active and digest(actual)==(chosen or shadow)['sha'],'actual selected native raw parity'
   assert type(actual['actual_tonic_units']) is int and 0<=actual['actual_tonic_units']<=shared.remaining;spent+=actual['actual_tonic_units'];assert spent<=cumulative_units
   s=ns
  assert s.status!='running' or terminal is not None
  xfield=bind(q,m,g);v=np.zeros_like(xfield);seen=np.zeros(xfield.shape,bool)
  for row in rows:
   r=row['receipt']
   for z,j in enumerate(r['decision']['batches']):
    if j is None or not r['qualified'][z]:continue
    b=p.batches[z][j]
    for i,k in zip(b.positions,b.branches,strict=True):assert not seen[z,i];seen[z,i]=True;v[z,i]=r['readback'][z][k]/p.scale
  err=float(np.max(abs(v-xfield)));ok=bool(s.status=='support_complete' and np.array_equal(seen,xfield>0) and err<=1e-4)
  if ok:assert inverse_numeric(q,m,g,v,seen)['status']=='detached_numeric_only'
  assert q.validate(m).payload==before and learned(core)==wt
  counts=dict(shadow=sum(1 for r in rows),stock_probe=sum(len(r['candidates']) for r in rows),active_preview=sum(c['active_preview'] is not None for r in rows for c in r['candidates']),committed=s.index)
  assert counter==counts
  return dict(mode=mode,start=clock,baseline=pin,records=rows,status='terminal_budget_refusal' if terminal is not None else s.status,terminal=terminal,route_ticks=s.index,preview_ticks=counts['shadow']+counts['stock_probe']+counts['active_preview'],counts=counts,spent=s.spent,tonic_spent_units=spent,cursor=s.cursor,chain=s.chain,h_unchanged=True,field=dict(status='qualified_support_assisted' if ok else 'refused',observed=int(seen.sum()),required=int((xfield>0).sum()),max_error=err,values=v.tolist() if ok else None),wall=time.perf_counter()-wall)
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and learned(core)==wt

def run(seed,assets,directory,tick_units,cumulative_units,include_sham):
 SharedLimits(tick_units,cumulative_units,0,'local').validate()
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
 out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='experimental actual four-zone staged current joint tonic preview; native top2 unchanged; no speech; local-only branch witness, no published weights',tick_units=tick_units,cumulative_units=cumulative_units,include_sham=include_sham,physical_ticks=0,preview_ticks=0,sources=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.neurons_per_column==128 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks']
  freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
  d['capacities']=caps;d['top_k']=core.moe_cortex.top_k_active;d['frozen_weight_sha']=learned(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();d['rest_clock']=clocks(core);d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];save()
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
  for name in sorted(w.states)[:2]:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));src=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),arms={});d['sources'].append(src)
   try:g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs,p=build(q,m,g,trees)
   except ValueError as ex:src.update(status='geometry_refused',reason=str(ex));save();continue
   src.update(status='mapped',g=asdict(g),plan=asdict(p),codecs=[asdict(c) if c else None for c in cs]);save()
   for label,mode in [('stock','correct'),('joint','correct')]+([('joint_sham','sham')] if include_sham else []):
    counter=dict(preview=0,committed=0) if label=='stock' else dict(shadow=0,stock_probe=0,active_preview=0,committed=0)
    def checkpoint(raw):
     with (directory/f'{seed}.{name}.{label}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
     (directory/f'{seed}.progress.json').write_text(json.dumps(dict(source=name,mode=label,counts=counter)))
    try:
     with core.evaluation_context():
      r=stock_trial(core,q,m,g,cs,p,mode,counter,checkpoint) if label=='stock' else joint_trial(core,q,m,g,cs,p,mode,counter,checkpoint,tick_units,cumulative_units)
    except BaseException:
     d['failed_arm']=dict(source=name,label=label,counts=counter);save();raise
    assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and q.validate(m).payload==q.packet.payload
    if label=='stock':assert counter==dict(preview=r['preview_ticks'],committed=r['route_ticks'])
    else:assert counter==r['counts']
    d['physical_ticks']+=r['route_ticks'];d['preview_ticks']+=r['preview_ticks'];src['arms'][label]=r;save();print(seed,name,label,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],r.get('tonic_spent_units',0),flush=True)
   with core.evaluation_context():r=stock_control(core,src['arms']['joint']['route_ticks'])
   assert state_hash(core)==d['rest_sha'];src['stock_no_drive']=r;d['physical_ticks']+=r['physical_ticks'];save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--tick-units',type=int,required=True);p.add_argument('--cumulative-units',type=int,required=True);p.add_argument('--include-sham',action='store_true');a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,a.tick_units,a.cumulative_units,a.include_sham)
