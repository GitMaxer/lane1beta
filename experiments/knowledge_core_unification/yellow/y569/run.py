"""Directed native feedback connector g attenuation causal pilot.
No learned connector weights changed; no direct HKB delivery or speech."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,pair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,stock_control,PROMPT
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28381,28383,28387);N=4
def wt_pin(moe):return data_sha256({k:(v.col_indices,v.block_weights) for k,v in moe.inter_column_32x32.items()})
def norm(a):return sum((abs(F(float(v))) for v in np.asarray(a).ravel()),F(0))
def execute(core,x,edge):
 moe=core.moe_cortex;life=core.life;old=clocks(core);rows=[];cols={};prev={};meta={};weights=wt_pin(moe)
 def capture_prev(*a,**kw):
  assert not prev
  o=orig_prev(*a,**kw);prev.update({int(k):packed(v) for k,v in o.items()});return o
 def capture_moe(*a,**kw):
  assert not meta
  b=kw.get('broadcast',a[6] if len(a)>6 else None);meta['broadcast']=packed(b) if b is not None else None
  return orig_moe(*a,**kw)
 orig_prev=moe._previous_tick_col_spikes;orig_moe=moe.step
 def conn_call(key,orig,x_pre):
  assert key not in [tuple(r['edge']) for r in rows] and key[0] in prev and np.array_equal(unpack(prev[key[0]]),x_pre.detach().cpu().numpy())
  o=orig(x_pre);assert o.dtype==torch.float32 and bool(torch.isfinite(o).all());g=.5 if edge is not None and key==edge else 1.;ch=chemistry(core)
  if g!=1.:assert all(safety(ch)[z] for z in key) and bool(o.ne(0).any())
  y=o*g if g!=1. else o
  rows.append(dict(edge=key,tick=clocks(core),input=packed(x_pre),raw=packed(o),delivered=packed(y),gain=g,chemistry=ch,mode=moe.inter_column_32x32[key].last_execution_mode,weight_sha=data_sha256(moe.inter_column_32x32[key].block_weights)))
  return y
 def col_call(z,orig,*a,**kw):
  assert z not in cols
  fb=kw.get('x_fb',a[1] if len(a)>1 else None);ff=kw.get('x_ff',a[0] if a else None);assert fb is not None and ff is not None
  edges=[r for r in rows if r['edge'][1]==z];expected=torch.zeros_like(fb)
  for r in edges:expected=expected+fb.new_tensor(unpack(r['delivered']).copy())
  if meta['broadcast'] is not None:expected=expected+fb.new_tensor(unpack(meta['broadcast']).copy()).unsqueeze(0)
  assert torch.equal(expected,fb),'actual directed ordered feedback sum differs'
  cols[z]=dict(x_fb=packed(fb),x_ff=packed(ff),f_mod=float(kw['f_mod']),vip_mod=float(kw['vip_mod']),learn=bool(kw['learn']),chemistry=chemistry(core),edges=[r['edge'] for r in edges])
  out=orig(*a,**kw);cols[z]['spikes']=packed(out.s);return out
 with ExitStack() as st:
  st.enter_context(scoped(moe,'_previous_tick_col_spikes',capture_prev));st.enter_context(scoped(moe,'step',capture_moe))
  for k,c in moe.inter_column_32x32.items():
   orig=c.forward
   def hook(x_pre,_k=k,_o=orig):return conn_call(_k,_o,x_pre)
   st.enter_context(scoped(c,'forward',hook))
  for z,c in enumerate(moe.columns):
   orig=c.step
   def hook(*a,_z=z,_o=orig,**kw):return col_call(_z,_o,*a,**kw)
   st.enter_context(scoped(c,'step',hook))
  o=life.tick(core,x,hippocampal_learning_override=False)
 ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and clocks(core)==(old[0]+1,old[1]+1) and wt_pin(moe)==weights
 f=ff[0];assert set(cols)==set(f['active']) and len(prev)==N
 for z in f['active']:assert np.array_equal(unpack(cols[z]['spikes']),unpack(f['spikes'])[z])
 assert sum(r['gain']!=1. for r in rows)==int(edge is not None)
 return dict(frame=f,previous=prev,edges=rows,columns=cols,broadcast=meta['broadcast'],weights=weights)
def choose_edge(stock):
 ready=[r for r in stock['edges'] if all(safety(r['chemistry'])[z] for z in r['edge']) and np.any(unpack(r['raw'])!=0)]
 return tuple(min(ready,key=lambda r:(-norm(unpack(r['raw'])),r['edge']))['edge']) if ready else None
def causal(stock,active,edge):
 assert stock['frame']['active']==active['frame']['active'] and digest(stock['previous'])==digest(active['previous']) and stock['weights']==active['weights'] and digest(stock['broadcast'])==digest(active['broadcast'])
 for a,b in zip(stock['edges'],active['edges'],strict=True):
  for k in ('edge','tick','input','raw','chemistry','mode','weight_sha'):assert digest(a[k])==digest(b[k]),k
  u=unpack(a['raw']);v=unpack(b['delivered']);want=u*.5 if tuple(a['edge'])==edge else u
  assert np.array_equal(want,v)
 for z,a in stock['columns'].items():
  b=active['columns'][z]
  for k in ('x_ff','f_mod','vip_mod','learn','chemistry','edges'):assert digest(a[k])==digest(b[k]),k
  if edge is None or z!=edge[1]:assert digest(a['x_fb'])==digest(b['x_fb'])
 return dict(edge=edge,own_spike_difference=int(np.sum(unpack(stock['frame']['spikes'])!=unpack(active['frame']['spikes']))),mesh_winner_difference=int(np.sum(unpack(stock['frame']['source'])!=unpack(active['frame']['source']))),mesh_activity_difference=float(np.linalg.norm(unpack(stock['frame']['mesh'])-unpack(active['frame']['mesh']))),target_feedback_difference=0. if edge is None else float(np.linalg.norm(unpack(stock['columns'][edge[1]]['x_fb'])-unpack(active['columns'][edge[1]]['x_fb']))),suppressed_l1=pair(sum((norm(unpack(r['raw'])-unpack(r['delivered'])) for r in active['edges']),F(0))))
def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual directed previous-tick feedback g only, no source delivery/speech',physical_ticks=0,speculative_ticks=0,groups=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  moe=core.moe_cortex;life=core.life;assert moe.n_columns==4 and moe.top_k_active==2 and set(moe.inter_column_32x32)=={(z,(z+k)%4) for z in range(4) for k in (1,2)}
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));before=q.packet.payload
  pin=state_hash(core);rp=rng_pin();wt=learned(core);cw=wt_pin(moe);clock=clocks(core)
  d.update(h_sha=q.packet.h_sha,source_pin=q.packet.source_pin,rest_sha=pin,rest_clock=clock,rest_rng=rp,weight=wt,connector_weight=cw,connectors=[dict(edge=k,indices=packed(c.col_indices),weights=packed(c.block_weights),mode=c.last_execution_mode,crossover=c.crossover_density,n_pre=c.n_pre,n_post=c.n_post,block=c.block_size) for k,c in moe.inter_column_32x32.items()]);save()
  with core.evaluation_context():r=stock_control(core,8)
  assert state_hash(core)==pin;d['stock']=r;d['physical_ticks']+=8;save()
  with core.evaluation_context():
   x=core.compute_stimulus_vec64(core.encode_text(PROMPT))
   for i in range(8):
    require_quiescent_prediction_credit(core.spiking_language_loop,'Y569 current edge group');assert getattr(core,'external_sleep_phase_fn',None) is None
    clk=clocks(core);pr=rng_pin();pre=state_hash(core);snap=life.export_tick_snapshot(core);root=data_sha256(snap);assert snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'}
    def observe(e):
     try:r=execute(core,x,e);d['speculative_ticks']+=1
     finally:life.restore_tick_snapshot(core,snap)
     assert data_sha256(life.export_tick_snapshot(core))==root and rng_pin()==pr and clocks(core)==clk and core.life is life
     return r
    stock=observe(None);assert i!=0 or digest(stock['frame'])==digest(d['stock']['frames'][0]);edge=choose_edge(stock);candidate=observe(edge) if edge is not None else stock;diff=causal(stock,candidate,edge)
    assert state_hash(core)==pre and rng_pin()==pr and clocks(core)==clk and learned(core)==wt and wt_pin(moe)==cw and q.validate(m).payload==before
    actual=execute(core,x,edge);d['physical_ticks']+=1;assert digest(actual)==digest(candidate)
    d['groups'].append(dict(root=root,pre=pre,rng=pr,clock=clk,stock=stock,candidate=candidate,actual=actual,difference=diff,selected_exact=True));save()
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and learned(core)==wt and wt_pin(moe)==cw and q.validate(m).payload==before
  d['status']='complete';save();print(seed,d['physical_ticks'],d['speculative_ticks'],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
