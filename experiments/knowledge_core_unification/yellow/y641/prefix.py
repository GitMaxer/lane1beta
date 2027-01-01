"""Native stock-prefix path with causal pre-current residual trigger. No new native logic before trigger."""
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
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import branch_increment
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import deliver,unpack,digest,pair,exact_sum
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze,PROMPTS
from experiments.knowledge_core_unification.yellow.y533.run import require_quiescent_prediction_credit
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,verify_current,start,pending,choices,propose,events,transition,lazy
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,remaining,finish,validate
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual,verify_current_residual
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y485.online import unpair
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y611.prior import proposal_panel
from experiments.knowledge_core_unification.yellow.y641.policy import seal,eligible,trigger_ok
SEEDS=(28781,28783,28787)
def advance_until(core,q,m,cs,p,s,g,l0,mode,counter,checkpoint,limit):
 assert mode in ('correct','sham')
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns)
 before=q.validate(m).payload
 pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);assert s.next_tick==clock[0]+1;life=core.life
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));rows=[];terminal=None;trigger=None;wall=time.perf_counter()
 def execute(decision,phase):
  deliveries={};branches={};locals_={}
  st=clocks(core);assert st[0]==st[1]==decision['tick']-1
  def dstep(z,tree,orig,c,*a,**kw):
   if c is None:
    assert not np.any(unpack(decision['targets'][z])>0)
    return orig(*a,**kw)
   assert z not in branches;c.verify(tree);q.validate(m)
   base=a[0] if a else kw['x_in'];ch=chemistry(core);assert ch['tick']==decision['tick']
   row=dict(raw_input=packed(base),prior_v=packed(tree.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core),chemistry=ch);branches[z]=row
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
   # Actual stock current only, no tonic intervention.
   o=call(*a,**kw)
   locals_[z]=dict(tick=st,stock_tonic=packed(a[3]),native_s=packed(o.s),native_v_s_pre_reset=packed(o.v_s_pre_reset),native_theta_eff=packed(o.theta_eff));return o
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
  ev=events(f,end[0],4,p.active_cap);measured=[];readback=[]
  for z in range(4):
   dd=deliveries.get(z);row=branches.get(z);c=cs[z];raw=None
   if dd is not None and np.any(unpack(dd['realized'])>0):
    assert row is not None and c is not None and safety(row['chemistry'])[z] and z in locals_
    try:raw=branch_increment(trees[z],row)[list(c.actual_branches)].tolist()
    except ValueError as ex:row['readback_refusal']=str(ex)
   measured.append(raw);readback.append(raw if ev[z] else None)
  ns,r=transition(p,s,decision,[deliveries.get(z) for z in range(4)],f,readback)
  return ns,dict(receipt=r,branch_rows=[branches.get(z) for z in range(4)],local_rows=[locals_.get(z) for z in range(4)],measured_branch=measured)
 for i in range(limit):
  if s.status!='running':break
  limit=pending(p,s)
  if limit['terminal']:terminal=limit;break
  ch=chemistry(core);safe=safety(ch);assert ch['tick']==s.next_tick-1
  assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y558 current preview group')
  st=clocks(core);prepin=state_hash(core);prerng=rng_pin();snap=life.export_tick_snapshot(core);assert snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'}
  root=data_sha256(snap);candidates=[]
  # ONLY current actual committed history and actual pre-chemistry determine
  # the detached prior proposal list. No current stock shadow label yet.
  l=None;pending_facet=None;nom=None;panel=None;cur=None
  if sum(len(bs)-s.cursor[z] for z,bs in enumerate(p.batches))==1:
   l=append_epoch(q,m,l0,g,p,[r['receipt'] for r in rows]) if rows else l0;pending_facet=eligible(q,m,l)
  if pending_facet is not None:
   cur=scope_state(core,q,m);assert cur['owner_sha']==prepin and cur['root_sha']==root and cur['rng']==prerng and cur['clock']==list(st) and cur['weight']==wt
   panel=proposal_panel(q,m,l,trees,safe);nom=seal(panel,cur)
  def preview(ss):
   d=propose(p,s,safe,ss,mode)
   try:
    ns,rr=execute(d,'preview');selected=all(rr['receipt']['qualified'][z] for z in ss)
    mass=sum((F(*v['mass']) for v in rr['receipt']['deliveries'] if v is not None),F(0));c=dict(subset=ss,status='qualified' if selected else 'refused',raw=rr,sha=digest(rr),cost_branch=pair(mass))
   finally:life.restore_tick_snapshot(core,snap)
   restored=dict(snapshot_sha=data_sha256(life.export_tick_snapshot(core)),rng=rng_pin(),clock=clocks(core),same_life=core.life is life)
   assert restored==dict(snapshot_sha=root,rng=prerng,clock=st,same_life=True);c['restored']=restored;c['physical_authority']=False
   checkpoint(dict(index=i,candidate=c,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root));return c
  # Only current same-root neutral observation of the native PRE-branch
  # route is used. It never authorizes positive source delivery.
  shadow=preview(());active=tuple(shadow['raw']['receipt']['frame']['active'])
  specs=[x for x in choices(p,s,safe) if set(x['subset'])<=set(active)]
  def evaluate(x):
   c=preview(x['subset']);assert tuple(c['raw']['receipt']['frame']['active'])==active,'native route changed across current interventions'
   candidates.append(c);return c
  chosen,proof=lazy(specs,evaluate)
  assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y558 group before actual')
  group=dict(sha=state_hash(core),weight=learned(core),rng=rng_pin(),clock=clocks(core),snapshot_sha=data_sha256(life.export_tick_snapshot(core)),source_unchanged=q.validate(m).payload==before,same_life=core.life is life)
  assert group==dict(sha=prepin,weight=wt,rng=prerng,clock=st,snapshot_sha=root,source_unchanged=True,same_life=True)
  if pending_facet is not None and trigger_ok(p,s,g,pending_facet,chosen,candidates):
   trigger=dict(prefix_committed=len(rows),current=cur,safe=list(safe),prior_ledger=asdict(l),pending_facet=pending_facet,nominal_panel=panel,nomination=nom,shadow=shadow,candidates=candidates,lazy=proof,group_verified=group,original_zone=candidates[0]['subset'][0]);checkpoint(dict(index=i,trigger=trigger));break
  d=propose(p,s,safe,chosen['subset'] if chosen else (),mode);ns,actual=execute(d,'committed')
  row=dict(pre_chemistry=ch,safe=safe,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root,shadow=shadow,candidates=candidates,lazy=proof,group_verified=group,selected=chosen['subset'] if chosen else None,**actual);rows.append(row);checkpoint(dict(index=i,committed=row))
  assert tuple(actual['receipt']['frame']['active'])==active and digest(actual)==(chosen or shadow)['sha'],'actual selected native parity'
  s=ns
 assert q.validate(m).payload==before and learned(core)==wt
 return s,dict(mode=mode,start=clock,baseline=pin,records=rows,status="terminal_budget_refusal" if terminal is not None else s.status,terminal=terminal,route_ticks=len(rows),preview_ticks=sum(1+len(r["candidates"]) for r in rows),spent=s.spent,cursor=s.cursor,chain=s.chain,h_unchanged=True,wall=time.perf_counter()-wall),trigger,x

