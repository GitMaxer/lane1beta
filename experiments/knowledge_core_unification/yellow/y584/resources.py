"""Actual physiological observation and independent native load arithmetic.
No physiological writes, no physical/energy authority."""
import math
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
N=4
def need(c,msg):
 if not c:raise ValueError(msg)
def stamp(v):return dict(v,sha=digest(v))
def body(v):
 need(v['sha']==digest({k:x for k,x in v.items() if k!='sha'}),'resource receipt integrity');return v
def vec(v,n=N,bounded=False):
 need(isinstance(v,(list,tuple)) and len(v)==n and all(type(x) in (float,int) and math.isfinite(float(x)) and x>=0 and (not bounded or x<=1) for x in v),'actual finite nonnegative resource vector')
 return [float(x) for x in v]
def _tensor64(v):
 need(torch.is_tensor(v) and v.device.type=='cpu' and v.dtype==torch.float64 and v.shape==(N,) and bool(torch.isfinite(v).all()),'actual native CPU FP64 resource tensor')
 return vec(v.tolist())
def _scal(v,bounded=False):
 need(type(v) in (int,float) and math.isfinite(float(v)) and v>=0 and (not bounded or v<=1),'actual finite resource scalar')
 return float(v)
def state(core):
 """Read-only exact native post/pre state. Local energy optional only."""
 c=core.chemistry;l=core.life;clk=clocks(core);need(clk[0]==clk[1]==c.tick and type(l.previous_load_tick) is int,'actual same native clocks')
 loc=[]
 for col in core.moe_cortex.columns:
  p=col.pyr;e=getattr(p,'energy',None);external=getattr(p,'external_energy',None)
  if e is None:loc.append(None);continue
  need(torch.is_tensor(e) and e.device.type=='cpu' and e.dtype in (torch.float32,torch.float64) and e.numel()>0 and bool(torch.isfinite(e).all()) and bool((e>=0).all()) and bool((e<=1).all()) and type(external) is bool,'actual optional local normalized ATP pool')
  loc.append(dict(external=external,minimum=float(e.min()),mean=float(e.double().mean()),maximum=float(e.max()),dtype=str(e.dtype),shape=list(e.shape)))
 need(len(loc)==N,'four native zones')
 li=c.last_inputs;need(isinstance(li,dict) and 'effective_load' in li and 'calcium_by_zone' in li,'actual applied native metabolic inputs')
 data=dict(tick=int(c.tick),clock=list(clk),phase=str(c.phase),atp=vec(_tensor64(c.zone_atp),bounded=True),ado=vec(_tensor64(c.zone_ado),bounded=True),global_ado=_scal(float(c.s.ado),True),zone_load=_tensor64(c.zone_load),effective_load=vec(li['effective_load']),applied_ca=vec(li['calcium_by_zone']),previous_load=_tensor64(l.previous_load),previous_ca_by_zone=_tensor64(l.previous_ca_by_zone),previous_ca=_scal(float(l.previous_ca)),previous_load_tick=l.previous_load_tick,calcium_half=_scal(float(c.physiology_cfg.calcium_half_saturation)),calcium_gain=_scal(float(c.physiology_cfg.calcium_load_gain)),local_energy=loc,physical_authority=False)
 return stamp(data)
def verify_state(v):
 body(v);need(v['physical_authority'] is False and type(v['tick']) is int and v['tick']>=0 and v['clock']==[v['tick']]*2 and v['previous_load_tick']==v['tick'] and v['phase'] in ('awake','nrem','rem'),'exact native current resource clock/phase')
 for k in ('atp','ado'):vec(v[k],bounded=True)
 for k in ('zone_load','effective_load','applied_ca','previous_load','previous_ca_by_zone'):vec(v[k])
 _scal(v['global_ado'],True);_scal(v['previous_ca']);need(_scal(v['calcium_half'])>0,'positive native calcium half saturation');_scal(v['calcium_gain'])
 need(len(v['local_energy'])==N,'optional per-zone ATP diagnostic inventory')
 for r in v['local_energy']:
  if r is not None:
   need(type(r['external']) is bool and r['dtype'] in ('torch.float32','torch.float64') and r['shape'] and all(type(a) is int and a>0 for a in r['shape']),'native local ATP diagnostic')
   vals=[_scal(r[k],True) for k in ('minimum','mean','maximum')];need(vals[0]<=vals[1]<=vals[2],'bounded local normalized ATP summary')
 return True
def load_result(w):
 """Independent exact reference arithmetic, CPU native observed scalars.
 Native current proxy intentionally includes fixed1.5 baseline (not extra
 experimental tonic); actual tonic cost stays a separate exact constraint."""
 need(type(w['tick']) is int and w['tick']>=1,'real observed load tick')
 cfg=w['config'];base=_scal(cfg['baseline_load'],True);sr=_scal(cfg['spike_reference_per_ms']);cr=_scal(cfg['current_reference']);need(sr>0 and cr>0,'native calibrated references')
 active=tuple(w['active']);need(1<=len(active)<=2 and len(set(active))==len(active) and all(type(z) is int and 0<=z<N for z in active),'native actual top2 load observation')
 need([r['zone'] for r in w['rows']]==list(active),'exact observed active zone order')
 load=[base]*N;ca=[0.]*N;counts=[0.]*N
 for r in w['rows']:
  z=r['zone'];count,sm,iff,ifb,iinh,noise,cal,pump,removed=[_scal(r[k]) for k in ('spike_count','spike_mean','i_ff','i_fb','i_inh','noise_mean','calcium_mean','pump_cost','removed')]
  need(count<=128 and count.is_integer() and sm==count/128,'actual binary spike measure')
  counts[z]=count;current=iff+ifb+iinh+1.5+noise
  load[z]+=sm/sr+current/cr;load[z]+=pump*removed;ca[z]=cal
 return dict(load=vec(load),counts=vec(counts),calcium=vec(ca),mean_calcium=sum(ca[z] for z in active)/max(1,len(active)))
def verify_load(w):
 body(w);need(w['physical_authority'] is False,'observed load only')
 r=load_result(w);need(r['load']==w['native_load'] and r['counts']==w['native_counts'] and r['calcium']==w['native_calcium'] and r['mean_calcium']==w['native_mean_calcium'] and w['native_load_tick']==w['tick'],'actual native stored observed load/calcium arithmetic')
 return r
def install_load_observer(core):
 """Caller enters returned scope around authorized real life.tick.
 The hook changes no native input/output; captures actual current native
 _observe_cortical_load arguments and verifies original stored outputs."""
 life=core.life;original=life._observe_cortical_load;rows=[]
 def observed(owner,out):
  need(owner is core and not rows,'exact one current native load observation')
  ids=list(map(int,out.active_expert_ids));cfg=life.cfg;local=[]
  for z in ids:
   col=core.moe_cortex.columns[z];p=col.pyr
   need(col._last_s.device.type=='cpu','supported actual CPU native load audit')
   local.append(dict(zone=z,spike_count=float(col._last_s.sum()),spike_mean=float(col._last_s.float().mean()),i_ff=float(p.last_i_ff.abs().mean()),i_fb=float(p.last_i_fb.abs().mean()),i_inh=float(p.last_i_inh.abs().mean()),noise_mean=float(p.noise.abs().mean()),calcium_mean=float(p.ca.mean()),pump_cost=float(col._mod_ctx.get('scco_ca_cost',0.0)),removed=float(getattr(p,'last_scco_ca_removed',0.0))))
  r=original(owner,out);load,counts=r
  w=stamp(dict(tick=int(core.chemistry.tick),active=ids,config=dict(baseline_load=float(cfg.baseline_load),spike_reference_per_ms=float(cfg.spike_reference_per_ms),current_reference=float(cfg.current_reference)),rows=local,native_load=vec(load),native_counts=vec(counts),native_calcium=_tensor64(life.previous_ca_by_zone),native_mean_calcium=float(life.previous_ca),native_load_tick=int(life.previous_load_tick),physical_authority=False))
  need(w['native_load']==_tensor64(life.previous_load),'actual returned vs stored native load')
  verify_load(w);rows.append(w);return r
 return scoped(life,'_observe_cortical_load',observed),rows
def transition(pre,post,witness,scope,frame):
 verify_state(pre);verify_state(post);r=verify_load(witness)
 need(post['tick']==pre['tick']+1==scope['tick']==frame['tick']==witness['tick'] and witness['active']==frame['active'],'actual current resource action scope')
 need(post['previous_load']==r['load'] and post['previous_ca_by_zone']==r['calcium'] and post['previous_ca']==r['mean_calcium'],'new actual stored next-tick load/calcium')
 # Original physiology.advance applies PRIOR actual measurements before
 # current cortex. Verify delayed-source semantics, not estimated savings.
 need(post['zone_load']==pre['previous_load'],'actual applied prior raw load')
 ca=pre['previous_ca_by_zone'][:]
 if not any(ca) and pre['previous_ca']>0:ca=[pre['previous_ca']]*N # native legacy scalar fallback
 need(post['applied_ca']==ca and post['calcium_half']==pre['calcium_half'] and post['calcium_gain']==pre['calcium_gain'],'actual applied previous calcium/config')
 cc=torch.tensor(ca,dtype=torch.float64);hh=post['calcium_half'];gg=post['calcium_gain'];tot=cc+hh
 if hh>=1e291 and bool(torch.isinf(tot).any()):sig=torch.where(torch.isinf(tot),1./(1.+hh/cc),cc/tot)
 else:sig=cc/tot
 eff=torch.tensor(pre['previous_load'],dtype=torch.float64)+gg*sig
 need(vec(eff.tolist())==post['effective_load'],'actual native effective prior load arithmetic')
 # Bind current actual load spike counts to this native frame, no raw
 # model/energy inferred from a downstream label.
 from experiments.knowledge_core_unification.yellow.y485.online import unpack
 sp=unpack(frame['spikes']);need(sp.shape==(N,1,128),'actual native spike population frame')
 need(r['counts']==[float(sp[z].sum()) if z in witness['active'] else 0. for z in range(N)],'actual current native load spike receipt')
 return stamp(dict(scope=scope,pre_sha=pre['sha'],post=post,load_witness=witness,frame_sha=digest(frame),physical_authority=False,causal_effect=False,energy_authority=False))
def verify_transition(receipt,pre,scope,frame):
 body(receipt);need(digest(receipt)==digest(transition(pre,receipt['post'],receipt['load_witness'],scope,frame)),'original actual resource transition replay');return True
