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

def trial(core,q,m,g,cs,p,mode,counter,checkpoint):
 assert mode in ('correct','sham')
 columns=tuple(core.moe_cortex.columns);trees=tuple(c.dendrite for c in columns)
 before=q.validate(m).payload;assert verify_current(q,m,g,trees,cs,p)
 baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);clock=clocks(core);s=start(p,clock[0]);life=core.life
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
 try:
  for i in range(64):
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
  return dict(mode=mode,start=clock,baseline=pin,records=rows,status='terminal_budget_refusal' if terminal is not None else s.status,terminal=terminal,route_ticks=s.index,preview_ticks=sum(1+len(r['candidates']) for r in rows),spent=s.spent,cursor=s.cursor,chain=s.chain,h_unchanged=True,field=dict(status='qualified_support_assisted' if ok else 'refused',observed=int(seen.sum()),required=int((xfield>0).sum()),max_error=err,values=v.tolist() if ok else None),wall=time.perf_counter()-wall)
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and learned(core)==wt

def stock_control(core,ticks):
 baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);start=clocks(core);x=core.compute_stimulus_vec64(core.encode_text(PROMPT));frames=[]
 try:
  for i in range(ticks):
   o=core.life.tick(core,x,hippocampal_learning_override=False);f=[frame(v) for v in o.zone_event_frames];assert len(f)==1 and f[0]['tick']==start[0]+i+1;frames+=f
  assert learned(core)==wt
  return dict(scope='actual_neutral_stock_no_branch_control',physical_ticks=ticks,start=start,frames=frames)
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start and learned(core)==wt

def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
 out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual four-zone post-branch stock carrier, no speech or active tonic',physical_ticks=0,preview_ticks=0,sources=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.neurons_per_column==128 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks']
  freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
  d['capacities']=caps;d['top_k']=core.moe_cortex.top_k_active;d['frozen_weight_sha']=learned(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();d['rest_clock']=clocks(core)
  d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];save()
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
  for name in sorted(w.states)[:2]:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));src=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),arms={});d['sources'].append(src)
   try:g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs,p=build(q,m,g,trees)
   except ValueError as ex:src.update(status='geometry_refused',reason=str(ex));save();continue
   src.update(status='mapped',g=asdict(g),plan=asdict(p),codecs=[asdict(c) if c else None for c in cs]);save()
   for mode in ('correct','sham'):
    counter=dict(preview=0,committed=0)
    def checkpoint(raw):
     with (directory/f'{seed}.{name}.{mode}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
     (directory/f'{seed}.progress.json').write_text(json.dumps(dict(source=name,mode=mode,counts=counter)))
    with core.evaluation_context():r=trial(core,q,m,g,cs,p,mode,counter,checkpoint)
    assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and counter==dict(preview=r['preview_ticks'],committed=r['route_ticks'])
    d['physical_ticks']+=r['route_ticks'];d['preview_ticks']+=r['preview_ticks'];src['arms'][mode]=r;save();print(seed,name,mode,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],flush=True)
   with core.evaluation_context():r=stock_control(core,src['arms']['correct']['route_ticks'])
   assert state_hash(core)==d['rest_sha'];src['stock_control']=r;d['physical_ticks']+=r['physical_ticks'];save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
