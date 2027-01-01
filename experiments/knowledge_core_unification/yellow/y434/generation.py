"""Native full-vocab greedy generation with a scoped post-CA3 sidecar.

Only actual preparation ticks receive the drive. The production decoder and
its native EOS remains entirely unchanged. Optional comparator is a separately
reported intervention with unbalanced tonic-current costs, not equal dose.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import random
from functools import wraps
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.resonant import make_drive,pre_delta
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y395.local import propose
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from .calibration import AnchorPlan
ARMS=('stock','post','sham','post_comp','sham_comp')

def run(core,case,qualified,memory,seed,arm,*,budget=.4,anchor):
    if arm not in ARMS or type(anchor) is not AnchorPlan:raise ValueError('arm/anchor')
    anchor.validate(core)
    if len(core.spiking_language_loop.token_ids)!=50257:raise ValueError('full vocab required')
    if type(qualified) is not QualifiedPacket:raise ValueError('actual HKB qualification required')
    pkt=qualified.validate(memory)
    half=.5 if arm=='both' else 1.
    raw=make_drive(pkt,[1.,1.],budget*half,sham=False)
    if raw.shape!=(2,128) or not np.isfinite(raw).all() or min(raw.ravel())<0 or abs(raw.sum()-budget*half)>1e-8:raise ValueError('invalid drive budget')
    post=(np.roll(raw,17,axis=1) if arm in ('sham','sham_comp') else raw) if arm in ('post','both','sham','post_comp','sham_comp') else raw*0
    pre=pre_delta(raw) if arm in ('pre','both') else np.zeros(64)
    def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def rng_pin():
        n=np.random.get_state();return data_sha256((torch.random.get_rng_state(),(n[0],n[1].tolist(),*n[2:]),random.getstate()))
    baseline=digest();rng=rng_pin();start=clocks()
    rows=[];cleanup=[];columns={};pyrs={};phase=False;target_owner=core;ro=core.dendritic_plateau_readout
    column_index={id(c):i for i,c in enumerate(core.moe_cortex.columns)};pyr_index={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
    C=type(core);R=type(ro);Col=type(core.moe_cortex.columns[0]);P=type(core.moe_cortex.columns[0].pyr)
    clean=R.clean_up_stimulus_in_ca3_attractor;seq=C._prepare_language_sequence;tick=C._single_tick_cortical_step;col=Col.step;pyr=P.step
    @wraps(clean)
    def clean_wrapper(self,q,*a,**kw):
        if self is not ro:return clean(self,q,*a,**kw)
        qualified.validate(memory)
        value=q+q.new_tensor(pre).reshape(q.shape) if arm in ('pre','both') else q
        p,info=clean(self,value,*a,**kw)
        cleanup.append(dict(raw=packed(q),presented=packed(value),result=packed(p),idx=int(ro.last_top_pole_idx),admitted=bool(info),score=float(info[0][0]) if info else None))
        return p,info
    @wraps(seq)
    def seq_wrapper(self,*a,**kw):
        nonlocal phase
        if self is not target_owner:return seq(self,*a,**kw)
        phase=True
        try:return seq(self,*a,**kw)
        finally:phase=False
    @wraps(tick)
    def tick_wrapper(self,*a,**kw):
        if self is not target_owner or not phase:return tick(self,*a,**kw)
        qualified.validate(memory);before=clocks();columns.clear();pyrs.clear()
        o=tick(self,*a,**kw);f=o.zone_event_frames[-1];after=clocks();active=list(map(int,f.active_zone_ids))
        if after!=(before[0]+1,before[1]+1) or set(active)!=set(columns) or set(active)!=set(pyrs):raise RuntimeError('physical route/clock mismatch')
        ch=f.chemistry;chem=None if ch is None else dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()})
        ms=f.mesh_final_source.detach().cpu().numpy()
        rows.append(dict(tick=int(f.tick_id),clocks=[before,after],input=packed(a[0]),active=active,delivered_configured_ampa=sum(x['drive_mass'] for x in columns.values()),columns=dict(columns),pyramidal=dict(pyrs),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),mesh_source=packed(f.mesh_final_source),current_events=int(np.sum(ms>=0)),chemistry=chem))
        return o
    @wraps(col)
    def col_wrapper(self,*a,**kw):
        if id(self) not in column_index or not phase:return col(self,*a,**kw)
        i=column_index[id(self)];x=a[0] if a else kw['x_ff'];batch=x.shape[0] if x.ndim==2 else 1;d=x.new_tensor(post[i]).reshape(1,-1).expand(batch,-1)
        if i in columns or 'role_vsa_basal_drive' in kw:raise RuntimeError('multiple route or pre-existing drive')
        columns[i]=dict(drive_mass=float(d.sum()),drive=packed(d))
        if arm in ('post','both','sham','post_comp','sham_comp'):kw['role_vsa_basal_drive']=d
        return col(self,*a,**kw)
    @wraps(pyr)
    def pyr_wrapper(self,*a,**kw):
        if id(self) not in pyr_index or not phase:return pyr(self,*a,**kw)
        i=pyr_index[id(self)];basal=a[0] if a else kw['g_ampa'];local=None;refr=packed(self.refr);target=anchor.target(len(rows),i);candidate=None;rec=None
        # Do not recursively intercept the disposable clone's own step.
        if arm in ('post_comp','sham_comp') and target is None:local={'admitted_mask':False,'reason':'neutral_anchor_no_feasible_target','tonic_l1_actual':0.}
        if arm in ('post_comp','sham_comp') and target is not None:
            candidate,rec=propose(self,a,kw,zone=i,target=target,sham=arm=='sham_comp')
            if candidate is not None:
                current=a[3];new=torch.as_tensor(candidate,dtype=current.dtype,device=current.device).reshape(current.shape);a=(*a[:3],new,*a[4:])
                local={k:v for k,v in rec.items() if not isinstance(v,np.ndarray)};local['tonic_l1_actual']=float((new-current).abs().sum());local['eligible_count']=int(rec['eligible'].sum());local['gap_min']=float(rec['gap'].min());local['gap_max']=float(rec['gap'].max());local['slope_min']=float(rec['slope'].min());local['slope_max']=float(rec['slope'].max())
            else:local={'admitted_mask':False,'reason':'comparator unavailable','tonic_l1_actual':0.}
        o=pyr(self,*a,**kw)
        if local is not None:
            local['anchor_target']=target;local['actual_count']=int(o.s.sum())
            if 'predicted_count' in local:local['prediction_count_error']=abs(local['predicted_count']-local['actual_count'])
            if candidate is not None and rec is not None:
                observed=(o.v_s_pre_reset-o.theta_eff).detach().float().cpu().numpy();forecast=rec['gap']+rec['slope']*(new-current).detach().float().cpu().numpy();local['max_margin_error']=float(np.max(abs(observed-forecast)))
        pyrs[i]=dict(basal=packed(basal),v_d=packed(o.v_d),v_a=packed(o.v_a),spikes=packed(o.s),refr_before=refr,local=local)
        return o
    try:
        with ExitStack() as st:
            for T,name,f in ((R,'clean_up_stimulus_in_ca3_attractor',clean_wrapper),(C,'_prepare_language_sequence',seq_wrapper),(C,'_single_tick_cortical_step',tick_wrapper),(Col,'step',col_wrapper),(P,'step',pyr_wrapper)):
                st.enter_context(scoped(T,name,f))
            outcome=run_native_generation_probe(core,[case],max_tokens=3,max_physical_ticks=500,max_seconds=180.,release_adaptation=False)
        qualified.validate(memory)
        if digest()!=baseline or clocks()!=start:raise RuntimeError('native evaluation rollback mismatch')
        if rng_pin()!=rng:raise RuntimeError('native RNG rollback mismatch')
        return dict(arm=arm,seed=seed,source_pin=pkt.source_pin,h_sha=pkt.h_sha,source_address=list(qualified.address),source_owner=qualified.owner,memory_generation=qualified.generation,source_pins=qualified.pins,field_mask=qualified.field_mask,anchor_receipt_sha=anchor.receipt_sha,anchor_targets=anchor.targets,baseline_sha=baseline,rng_sha=rng,budget=budget,configured_pre_l1=float(abs(pre).sum()),configured_post_l1=float(post.sum()),start=start,end=(start[0]+len(rows),start[1]+len(rows)),physical_ticks=len(rows),generation_physical_ticks=outcome['physical_ticks'],rollback_exact=True,cleanup=cleanup,rows=rows,generation=outcome)
    finally:
        if digest()!=baseline or clocks()!=start:raise RuntimeError('exact native transaction did not roll back')
