"""Controlled actual mid-route adaptation pilot; no learned routing claim."""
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
SEEDS=(28351,28353,28357)
def advance(core,q,m,cs,p,s,mode,counter,checkpoint,limit):
 assert mode in ('correct','sham')
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns)
 before=q.validate(m).payload
 pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);assert s.next_tick==clock[0]+1;life=core.life
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));rows=[];terminal=None;wall=time.perf_counter()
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
  d=propose(p,s,safe,chosen['subset'] if chosen else (),mode);ns,actual=execute(d,'committed')
  row=dict(pre_chemistry=ch,safe=safe,pre_sha=prepin,pre_rng=prerng,snapshot_sha=root,shadow=shadow,candidates=candidates,lazy=proof,group_verified=group,selected=chosen['subset'] if chosen else None,**actual);rows.append(row);checkpoint(dict(index=i,committed=row))
  assert tuple(actual['receipt']['frame']['active'])==active and digest(actual)==(chosen or shadow)['sha'],'actual selected native parity'
  s=ns
 assert q.validate(m).payload==before and learned(core)==wt
 return s,dict(mode=mode,start=clock,baseline=pin,records=rows,status="terminal_budget_refusal" if terminal is not None else s.status,terminal=terminal,route_ticks=len(rows),preview_ticks=sum(1+len(r["candidates"]) for r in rows),spent=s.spent,cursor=s.cursor,chain=s.chain,h_unchanged=True,wall=time.perf_counter()-wall)

def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
 f=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='one controlled mid-route ATP/ADO perturbation; immutable partial factual custody; no spontaneous plasticity',physical_ticks=0,preview_ticks=0,arms={})
 def save():f.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
  d['capacities']=caps;d['weight']=learned(core);d['rest_sha']=state_hash(core);d['rest_clock']=clocks(core);d['rest_rng']=rng_pin();d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
  g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs,p=build(q,m,g,trees);d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),geometry=asdict(g),plan=asdict(p));save()
  def arm(label,counter):
   assert verify_current(q,m,g,trees,cs,p);s=start(p,clocks(core)[0]);l=begin(q,m,clocks(core)[0],p.budget,p.scale);prefix=[];prefix_steps=[]
   def checkpoint(raw):
    with (directory/f'{seed}.{label}.journal.jsonl').open('a') as h:h.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
    (directory/f'{seed}.progress.json').write_text(json.dumps(dict(mode=label,counts=counter)))
   for i in range(4):
    if s.status!='running':break
    s,r=advance(core,q,m,cs,p,s,'correct',counter,checkpoint,1);prefix_steps.append(r);prefix.extend(x['receipt'] for x in r['records'])
    if not r['records']:break
    ll=append_epoch(q,m,l,g,p,prefix);vv,seen=validate(q,m,ll)
    if seen.any():break
   prior=dict(steps=prefix_steps,status='prefix_observed',end_clock=clocks(core),end_rng=rng_pin(),end_sha=state_hash(core))
   if not prefix:return dict(status='prefix_no_ticks',prefix=prior)
   ll=append_epoch(q,m,l,g,p,prefix);vv,seen=validate(q,m,ll);prior.update(ledger=asdict(ll),observed=int(seen.sum()))
   pending_mask=(q.packet.h()>0)&~seen
   if not seen.any() or not pending_mask.any() or s.status!='running':return dict(status='prefix_admission_refused',prefix=prior)
   block=min(g.facet_zone[i] for i in np.flatnonzero(pending_mask.any(axis=1)))
   old_ch=chemistry(core);assert all(safety(old_ch))
   if label!='unperturbed':
    # Fast physiological variables only; no learned tensors or guard changes.
    with torch.no_grad():core.chemistry.zone_atp[block]=.20;core.chemistry.zone_ado[block]=.80
    ch=chemistry(core);assert tuple(i!=block for i in range(4))==safety(ch) and learned(core)==d['weight']
   else:ch=chemistry(core)
   root=dict(sha=state_hash(core),rng=rng_pin(),clock=clocks(core),chemistry=ch,blocked=block)
   remain_ticks=l.start_tick+l.max_ticks-ll.next_tick+1
   if label in ('unperturbed','frozen'):
    ss,r=advance(core,q,m,cs,p,s,'correct',counter,checkpoint,remain_ticks)
    ll2=append_epoch(q,m,l,g,p,prefix+[x['receipt'] for x in r['records']])
    v,obs=validate(q,m,ll2);spent=ll2.spent;newg=g;newp=p
   else:
    rr=remaining(q,m,ll,caps,safety(ch))
    if rr['status']!='mapped_residual':return dict(status=rr['status'],prefix=prior,root=root)
    newg=rr['geometry']
    try:cc,newp=build_residual(q,m,ll,newg,trees)
    except ValueError as ex:return dict(status='remaining_dose_refusal',reason=str(ex),prefix=prior,root=root)
    assert verify_current_residual(q,m,ll,newg,trees,cc,newp)
    ss,r=advance(core,q,m,cc,newp,start(newp,clocks(core)[0]),'sham' if label=='sham' else 'correct',counter,checkpoint,remain_ticks)
    if label=='remap':
     ll2=append_epoch(q,m,ll,newg,newp,[x['receipt'] for x in r['records']]) if r['records'] else ll
     v,obs=validate(q,m,ll2);spent=ll2.spent
    else:
     # Separate diagnostic only; never insert sham values into factual ledger.
     v=vv.copy();obs=seen.copy();pos={(z,j+k):(i,k) for i,(z,j) in enumerate(zip(newg.facet_zone,newg.facet_offset,strict=True)) for k in range(4)}
     for row in r['records']:
      ar=row['receipt']
      for z,j in enumerate(ar['decision']['batches']):
       if j is None or not ar['qualified'][z]:continue
       b=newp.batches[z][j]
       for pp,kb in zip(b.positions,b.branches,strict=True):
        i,k=pos[z,pp];assert not obs[i,k];v[i,k]=ar['readback'][z][kb]/newp.scale;obs[i,k]=True
     spent=pair(unpair(ll.spent)+unpair(ss.spent))
   assert np.array_equal(v[seen],vv[seen]) and unpair(spent)<=unpair(l.budget) and clocks(core)[0]-l.start_tick<=l.max_ticks and q.validate(m).payload==before
   error=float(np.max(abs(v-q.packet.h())));ok=np.array_equal(obs,q.packet.h()>0) and error<=1e-4
   return dict(status='qualified_support_assisted' if ok else 'refused',prefix=prior,root=root,geometry=asdict(newg),plan=asdict(newp),continuation=r,observed=int(obs.sum()),required=int((q.packet.h()>0).sum()),max_error=error,spent=spent,ticks=clocks(core)[0]-l.start_tick,old_prefix_exact=True)
  for label in ('unperturbed','frozen','remap','sham'):
   counter=dict(committed=0,preview=0)
   with core.evaluation_context():r=arm(label,counter)
   assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==d['weight'] and q.validate(m).payload==before
   d['physical_ticks']+=counter['committed'];d['preview_ticks']+=counter['preview'];d['arms'][label]=r;save();print(seed,label,r['status'],counter,flush=True)
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
