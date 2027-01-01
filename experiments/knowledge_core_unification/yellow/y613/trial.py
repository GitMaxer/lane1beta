"""Fresh actual four-zone current HKB source field carrier, stock-only.
Native top-k route untouched. Exact current zero-drive shadow determines
current active set; separately executed current candidate and actual commit.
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
SEEDS=(28341,28343,28347)
PROMPT=PROMPTS[0]

def chemistry(core):
 c=core.chemistry;return dict(tick=int(c.tick),phase=str(c.phase),atp=[float(v) for v in c.zone_atp],ado=[float(v) for v in c.zone_ado],global_ado=float(c.s.ado))
def safety(ch):
 assert len(ch['atp'])==len(ch['ado'])==4 and all(np.isfinite(v) for v in (*ch['atp'],*ch['ado'],ch['global_ado']))
 return tuple(bool(ch['phase']=='awake' and a>=.25 and b<=.75 and ch['global_ado']<=.75) for a,b in zip(ch['atp'],ch['ado'],strict=True))

from guard import cert,admit_actual
from experiments.knowledge_core_unification.yellow.y613.chain import Boundary,_OneUse
from experiments.knowledge_core_unification.yellow.y610.cfast.fast import exact_sha256

def trial(core,q,m,g,cs,p,mode,counter,journal_path,reuse):
 assert mode in ('correct','sham')
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns)
 before=q.validate(m).payload;assert verify_current(q,m,g,trees,cs,p)
 baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);s=start(p,clock[0]);life=core.life
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));rows=[];terminal=None;wall=time.perf_counter();carry=None;mutation_epoch=0;stats=dict(owner_hash=0,snapshot_export=0,snapshot_hash=0,rng_pin=0,learned_pin=0,source_check=0,reused=0);times={k:0. for k in ('owner_hash','snapshot_export','snapshot_hash','rng_pin','learned_pin','source_check')};hash_receipts=[]
 # Internal journal only: static local Path and serialized immutable observation;
 # no external callback, core argument, arbitrary hook, or asynchronous yield.
 assert isinstance(journal_path,Path) and type(reuse) is bool
 def checkpoint(raw):
  line=json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n'
  with journal_path.open('a') as f:f.write(line)
 def measure(k,fn):
  t=time.perf_counter();v=fn();times[k]+=time.perf_counter()-t;stats[k]+=1;return v
 def owner(role,index):
  # Independently recompute BOTH full digest algorithms on the same live read-only
  # full export. No cross-call memo. Native snapshot/root and all other hashes
  # still use their original reference methods. No authority on mismatch.
  def call():
   t=time.perf_counter();tree=core.export_runtime_state(reuse_tensors=True,versions={});export_s=time.perf_counter()-t
   t=time.perf_counter();v,backend=exact_sha256(tree,return_backend=True);c_s=time.perf_counter()-t
   t=time.perf_counter();ref=data_sha256(tree);ref_s=time.perf_counter()-t
   assert v==ref,'C full owner digest and independently computed native reference diverge'
   hash_receipts.append(dict(role=role,index=index,sha=v,reference_sha=ref,backend=backend,export_seconds=export_s,c_seconds=c_s,reference_seconds=ref_s,physical_authority=False))
   return v
  return measure('owner_hash',call)
 def rng():return measure('rng_pin',rng_pin)
 def weight():return measure('learned_pin',lambda:learned(core))
 def source():return measure('source_check',lambda:q.validate(m).payload==before)
 def snapshot():
  sp=measure('snapshot_export',lambda:life.export_tick_snapshot(core));assert sp['runtime_version']==2 and set(sp['roots'])=={'life','chemistry','son_column','moe_cortex'};return sp
 def root_sha(sp):return measure('snapshot_hash',lambda:data_sha256(sp))
 def execute(decision,phase):
  nonlocal mutation_epoch
  assert carry is None
  mutation_epoch+=1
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
 try:
  for i in range(64):
   if s.status!='running':break
   limit=pending(p,s)
   if limit['terminal']:terminal=limit;break
   ch=chemistry(core);safe=safety(ch);assert ch['tick']==s.next_tick-1
   assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y558 current preview group')
   st=clocks(core);all_specs=choices(p,s,safe);pre_group=None;reuse_in=None
   if carry is not None:
    assert reuse and not all_specs
    b,snap=carry.consume(owner_scope=id(core),life_scope=id(life),mutation_epoch=mutation_epoch,plan_sha=p.identity,chain_sha=s.chain,next_tick=s.next_tick,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,observed_clock=st,inside_same_stack=True,no_intervening_callback_or_mutation=True)
    carry=None;prepin=b.owner_sha;prerng=b.rng_sha;root=b.snapshot_sha;pre_group=b.group();reuse_in=b.receipt();stats['reused']+=1
   else:
    prepin=owner('pre',i);prerng=rng();snap=snapshot();root=root_sha(snap)
    if not all_specs:pre_group=dict(sha=prepin,weight=weight(),rng=prerng,clock=st,snapshot_sha=root,source_unchanged=source(),same_life=core.life is life)
   candidates=[];empty=None
   if not all_specs:assert pre_group['weight']==wt and pre_group['source_unchanged'] and pre_group['same_life']
   def preview(ss):
    nonlocal mutation_epoch
    d=propose(p,s,safe,ss,mode)
    try:
     ns,rr=execute(d,'preview');selected=all(rr['receipt']['qualified'][z] for z in ss)
     mass=sum((F(*v['mass']) for v in rr['receipt']['deliveries'] if v is not None),F(0));c=dict(subset=ss,status='qualified' if selected else 'refused',raw=rr,sha=digest(rr),cost_branch=pair(mass))
    finally:
     life.restore_tick_snapshot(core,snap);mutation_epoch+=1
    restored=dict(snapshot_sha=root_sha(snapshot()),rng=rng(),clock=clocks(core),same_life=core.life is life)
    assert restored==dict(snapshot_sha=root,rng=prerng,clock=st,same_life=True);c['restored']=restored;c['physical_authority']=False
    checkpoint(dict(index=i,candidate=c,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root));return c
   # Only current same-root neutral observation of the native PRE-branch
   # route is used. It never authorizes positive source delivery.
   if not all_specs:
    empty=cert(p,s,ch,mode,pre_group,q.packet.source_pin,q.packet.h_sha);shadow=None;active=None;specs=[]
   else:
    shadow=preview(());active=tuple(shadow['raw']['receipt']['frame']['active']);specs=[x for x in all_specs if set(x['subset'])<=set(active)]
   def evaluate(x):
    c=preview(x['subset']);assert tuple(c['raw']['receipt']['frame']['active'])==active,'native route changed across current interventions'
    candidates.append(c);return c
   chosen,proof=lazy(specs,evaluate)
   assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y558 group before actual')
   group=dict(sha=owner('final',i),weight=weight(),rng=rng(),clock=clocks(core),snapshot_sha=root_sha(snapshot()),source_unchanged=source(),same_life=core.life is life)
   assert group==dict(sha=prepin,weight=wt,rng=prerng,clock=st,snapshot_sha=root,source_unchanged=True,same_life=True)
   d=propose(p,s,safe,chosen['subset'] if chosen else (),mode);ns,actual=execute(d,'committed')
   if empty is not None:
    assert chosen is None and group==pre_group and admit_actual(empty,p,s,ch,mode,group,q.packet.source_pin,q.packet.h_sha,actual,tonic_units=0)==ns
    post=dict(sha=owner('post',i),weight=weight(),rng=rng(),clock=clocks(core),source_unchanged=source(),same_life=core.life is life);assert post['weight']==wt and post['source_unchanged'] and post['same_life'] and post['clock']==(st[0]+1,st[1]+1)
    reuse_out=None
    # Only future adjacent empty group, determined from actual current post
    # chemistry and updated ledger. No lookahead tick or label.
    if reuse and ns.status=='running' and not pending(p,ns)['terminal'] and not choices(p,ns,safety(chemistry(core))):
     nxt=snapshot();nroot=root_sha(nxt)
     b=Boundary(id(core),id(life),mutation_epoch,p.identity,ns.chain,ns.next_tick,q.packet.source_pin,q.packet.h_sha,post['sha'],nroot,post['rng'],post['clock'],post['weight'],post['source_unchanged'],post['same_life'])
     carry=_OneUse(b,nxt);reuse_out=b.receipt()
   else:post=None;reuse_out=None
   row=dict(empty_frontier=empty,post_empty_commit=post,boundary_reuse_in=reuse_in,boundary_reuse_out=reuse_out,pre_chemistry=ch,safe=safe,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root,shadow=shadow,candidates=candidates,lazy=proof,group_verified=group,selected=chosen['subset'] if chosen else None,**actual);rows.append(row);checkpoint(dict(index=i,committed=row))
   if empty is None:assert tuple(actual['receipt']['frame']['active'])==active and digest(actual)==(chosen or shadow)['sha'],'actual selected native parity'
   s=ns
  assert carry is None,'unconsumed adjacent boundary at route stop'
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
  return dict(mode=mode,start=clock,baseline=pin,records=rows,status='terminal_budget_refusal' if terminal is not None else s.status,terminal=terminal,route_ticks=s.index,preview_ticks=sum(int(r['shadow'] is not None)+len(r['candidates']) for r in rows),spent=s.spent,cursor=s.cursor,chain=s.chain,h_unchanged=True,field=dict(status='qualified_support_assisted' if ok else 'refused',observed=int(seen.sum()),required=int((xfield>0).sum()),max_error=err,values=v.tolist() if ok else None),wall=time.perf_counter()-wall,boundary_counts=stats,boundary_seconds=times,reuse=reuse,full_hash_receipts=hash_receipts)
 finally:
  if carry is not None:carry.invalidate()
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and learned(core)==wt
