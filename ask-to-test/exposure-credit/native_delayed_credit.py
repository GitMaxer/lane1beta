"""Genesis exposure-time vs live-trace immediate teaching, component and
actual two-zone native physical ring owner. Fixed target-blind source events,
explicit lesson sign and no endogenous output forcing. No production edit."""
import argparse,collections,json,math,random
import numpy as np
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE,export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=173);p.add_argument('--initial-weight',type=float,default=.1);a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
def digest(x):return data_sha256(export_runtime_tree(x))
def data(x):return x.detach().cpu().tolist()
source='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844'
emit({'stage':'start','source_sha':source,'seed':a.seed,'torch':torch.__version__,'device':'cpu','dt_ms':1.,'initial_component_weight':a.initial_weight})
# 4×8 component with two actual PDSR block opens/closed (block size4).
# We measure immediate delta before/after learn, never between physical
# ticks, so the passive weight decay is not counted as lesson gain.
component=[]
for telemetry in (False,True):
 syn=GenesisSynapse(4,8,USSynapseCfg(density=1.,eta=.001),seed=a.seed,collect_telemetry=telemetry)
 syn.externally_clocked=True;syn.block_size=4
 syn.w_slow.fill_(a.initial_weight);syn.w_fast.fill_(a.initial_weight);syn.spine_health.fill_(.25)
 anchor=export_runtime_tree(syn);anchor_sha=digest(syn)
 old=torch.tensor([[1.,0.,0.,0.]]);post=torch.tensor([[1.,0.,1.,0.,0.,0.,0.,0.]])
 hint=torch.tensor([[.2]*4+[-.9]*4])
 for kind in ('same','repeat','novel','blank'):
  for sign in (-1,0,1):
   for policy in ('stock_live_trace','diagnostic_exposure_trace'):
    syn=load_runtime_tree(syn,anchor,_remove_missing_attributes=True);assert digest(syn)==anchor_sha
    # actual gated transmission on exposure, before clocked pretrace update.
    drive,gate=syn.drive_pdsr(old,hint,return_transmission_gate=True)
    syn.advance_time(1.,old,post,spend_resource=True)
    exposure=syn.z_pre.clone();t=1;later=None
    if kind!='same':
     later={'repeat':old,'novel':torch.tensor([[0.,1.,0.,0.]]),'blank':torch.zeros_like(old)}[kind]
     later_drive,later_gate=syn.drive_pdsr(later,hint,return_transmission_gate=True)
     syn.advance_time(1.,later,post,spend_resource=True);t=2
    present=syn.z_pre.clone();elig_before=syn.eligibility.clone()
    w0=syn.w.clone();fast0=syn.w_fast.clone();slow0=syn.w_slow.clone()
    err=torch.full((1,8),float(sign))
    if policy=='diagnostic_exposure_trace':syn.z_pre.copy_(exposure)
    used=syn.z_pre.clone()
    # da_phasic=0 isolates immediate supervised homosynaptic term, with all
    # native cooperative/heterosynaptic/weight-bound effects still active.
    out=syn.learn(err,old,post,.7,dt=1.,ach=.5,da_phasic=0.,transmission_gate=gate)
    assert torch.equal(syn.z_pre,used)
    if policy=='diagnostic_exposure_trace':syn.z_pre.copy_(present)
    assert torch.equal(syn.z_pre,present)
    dw=syn.w-w0
    component.append({'telemetry':telemetry,'pdsr_path':'indexed_rows' if telemetry else 'masked_dense_rows','kind':kind,'sign':sign,'policy':policy,'exposure_tick':1,'lesson_tick':t,'old_pre':data(old),'old_post':data(post),'old_gate':[data(g) for g in gate],'old_drive':data(drive),'later_pre':data(later) if later is not None else None,'exposure_pretrace':data(exposure),'present_pretrace':data(present),'used_pretrace':data(used),'combined_credit_pretrace':data(.6*old+.4*used),'pretrace_decay_residual':float((present-(exposure*math.exp(-1./syn.cfg.tau_x)+later.squeeze(0))).abs().max()) if later is not None else 0.,'eligibility_before':data(elig_before),'eligibility_after':data(syn.eligibility),'delta_w':data(dw),'delta_fast':data(syn.w_fast-fast0),'delta_slow':data(syn.w_slow-slow0),'old_contact_dw':float(dw[0,0]),'l1_delta':float(dw.abs().sum()),'owner_sha_after':digest(syn),'spine_age':data(syn.spine_age),'time_advance_count':t,'lesson_pretrace_no_extra_tick':True})
    syn=load_runtime_tree(syn,anchor,_remove_missing_attributes=True);assert digest(syn)==anchor_sha
 emit({'stage':'component_path','telemetry':telemetry,'exact_full_restore':True,'anchor_sha':anchor_sha,'rows':[r for r in component if r['telemetry']==telemetry]})
# Compare dense-mask vs row-indexed PDSR actual transmission and learning,
# not the telemetry owner's full digest (telemetry fields intentionally differ).
by={(r['telemetry'],r['kind'],r['sign'],r['policy']):r for r in component}
comparisons=[]
for k,r in by.items():
 tl,kind,sign,pol=k
 if tl:continue
 s=by[(True,kind,sign,pol)]
 fields=('old_gate','old_drive','exposure_pretrace','present_pretrace','eligibility_after','delta_w','delta_fast','delta_slow')
 comparisons.append({'kind':kind,'sign':sign,'policy':pol,'equal_fields':{f:r[f]==s[f] for f in fields}})
emit({'stage':'component_summary','dense_indexed':comparisons,'ratios':{str((sign,kind)):(by[(False,kind,sign,'stock_live_trace')]['old_contact_dw']/by[(False,'same',sign,'stock_live_trace')]['old_contact_dw'] if by[(False,'same',sign,'stock_live_trace')]['old_contact_dw']!=0 else None) for sign in (-1,1) for kind in ('repeat','novel','blank')}})

# Real native MoE physical ring: fixed route and sensory stimuli independent
# of target and sign, no forcing pyramidal activity. We disable local teaching
# with f_mod=0 during exposure but retain the native external physical clock;
# learning_enabled context stays True, subsequent historical apical lesson
# calls actual Genesis without changing old ring receipt.
cortex=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=32,seed=a.seed,collect_telemetry=True)
cortex.top_k_active=1
for col in cortex.columns:
 col.pyr.cfg.stochastic=False
 # Fixed 1ms physical fixture. Native configured dt remains unmodified.
old=torch.zeros(32);old[:8]=1.
nov=torch.zeros(32);nov[8:16]=1.
bias=torch.tensor([40.,-40.])
def ctx(tick):
 return dict(tick=tick,zone_atp=torch.ones(2),zone_ado=torch.zeros(2),ach=.5,ne=.5,da=.5,da_phasic=0.,p_release=.63,nmda_gain=1.3,histamine=.4,bdnf=.35,is_sleep_tick=False,learning_enabled=True,f_mod=0.)
initial=export_runtime_tree(cortex);initial_sha=digest(cortex)
records=[]
for kind in ('same','repeat','novel','blank'):
 for sign in (-1,0,1):
  for policy in ('stock_live_trace','diagnostic_exposure_trace'):
   cortex=load_runtime_tree(cortex,initial,_remove_missing_attributes=True);assert digest(cortex)==initial_sha
   col=cortex.columns[0]
   out1=cortex.step(old,f_mod=0.,learn=True,organism_context=ctx(1),routing_bias=bias)
   before=col._apical_credit_slot(1);assert before is not None
   receipt=data_sha256(before[0]);posts=data(before[0][3])
   exposure={k:getattr(col,k).z_pre.clone() for k in ('w_ff','w_rec','w_fb')}
   if kind!='same':
    later={'repeat':old,'novel':nov,'blank':torch.zeros_like(old)}[kind]
    out2=cortex.step(later,f_mod=0.,learn=True,organism_context=ctx(2),routing_bias=bias)
   resolved=col._apical_credit_slot(1);assert resolved is not None and data_sha256(resolved[0])==receipt
   present={k:getattr(col,k).z_pre.clone() for k in exposure}
   w0={k:getattr(col,k).w.clone() for k in exposure}
   before_elig={k:getattr(col,k).eligibility.clone() for k in exposure}
   ages={k:getattr(col,k).spine_age.clone() for k in exposure}
   clock_before=int(cortex.global_clock_tick)
   if policy=='diagnostic_exposure_trace':
    for k in exposure:getattr(col,k).z_pre.copy_(exposure[k])
   lesson=col.inject_apical_error(torch.full((1,32),float(sign)*.3),f_mod=.7,tick_id=1)
   used={k:getattr(col,k).z_pre.clone() for k in exposure}
   if policy=='diagnostic_exposure_trace':
    for k in exposure:getattr(col,k).z_pre.copy_(present[k])
   assert int(cortex.global_clock_tick)==clock_before and all(torch.equal(getattr(col,k).spine_age,ages[k]) for k in ages)
   syns={}
   for k in exposure:
    s=getattr(col,k);dw=s.w-w0[k];assert torch.equal(s.z_pre,present[k])
    syns[k]={'exposure_pretrace':data(exposure[k]),'present_pretrace':data(present[k]),'used_pretrace':data(used[k]),'delta_weight':data(dw),'l1_delta':float(dw.abs().sum()),'eligibility_before_sha':data_sha256(before_elig[k]),'eligibility_after_sha':data_sha256(s.eligibility),'eligibility_before_l1':float(before_elig[k].abs().sum()),'eligibility_after_l1':float(s.eligibility.abs().sum())}
   records.append({'kind':kind,'sign':sign,'policy':policy,'clock':clock_before,'exposure_tick':1,'old_receipt_sha':receipt,'post_event':posts,'actual_old_ff_pre':data(resolved[0][0]),'actual_old_rec_pre':data(resolved[0][2]),'actual_old_ff_gate':[data(g) for g in resolved[0][4]] if resolved[0][4] is not None else None,'lesson_error':data(lesson),'native_dt':col.pyr.cfg.dt,'synapses':syns,'owner_sha_after':digest(cortex),'old_receipt_unchanged':data_sha256(col._apical_credit_slot(1)[0])==receipt,'no_extra_elapsed_tick':True})
   cortex=load_runtime_tree(cortex,initial,_remove_missing_attributes=True);assert digest(cortex)==initial_sha
emit({'stage':'native_ring','initial_sha':initial_sha,'exact_full_restore':True,'rows':records})
emit({'stage':'summary','scope':'Native Genesis direct component and real two-column physical ring (fixed target-blind sensory input; no forced neuron spikes). Diagnostic exposure substitution only supplies historical pretrace argument temporarily and restores live trace, not a production patch. Signed DA zero isolates immediate error drive; stock behavior can represent deliberate temporally mixed credit policy.'})
