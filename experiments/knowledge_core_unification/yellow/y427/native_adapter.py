"""Disposable after-CA3 probe. Must be called on a dedicated frozen core.

This evaluates native query preparation ticks, not native language generation.
A separate full dictionary/EOS experiment is needed to establish speech.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import random
import numpy as np
if __package__:
    from .resonant import make_drive, pre_delta
else:
    from resonant import make_drive, pre_delta
if __package__:
    from .authority import QualifiedPacket
else:
    from authority import QualifiedPacket

ARMS=('stock','pre','post','both','sham')

@contextmanager
def scoped(obj,name,fn):
    own=name in vars(obj); saved=vars(obj).get(name)
    setattr(obj,name,fn)
    try:yield
    finally:
        if own:setattr(obj,name,saved)
        else:delattr(obj,name)


def packed(t):
    a=t.detach().cpu().contiguous().numpy().copy()
    return dict(shape=list(a.shape),dtype=a.dtype.str,data=a.tobytes().hex(),sha=sha256(a.tobytes()).hexdigest())


def run(core, prompt, qualified, memory, g, budget, arm):
    import torch
    from ziwago.organism.trainer_handoff import data_sha256
    if arm not in ARMS:raise ValueError('arm')
    if len(core.moe_cortex.columns)!=2 or any(c.pyr.theta.numel()!=128 for c in core.moe_cortex.columns):raise ValueError('probe requires 2x128 columns')
    if type(qualified) is not QualifiedPacket:raise ValueError('missing current source evidence')
    packet=qualified.validate(memory)
    for obj,attr in [(core,'learning_enabled'),(core.life,'learning_enabled'),(core.spiking_language_loop,'learning_enabled'),(core,'online_learning_enabled'),(core,'dialogue_writes_enabled'),(core,'external_online_learning_allowed')]:
        if getattr(obj,attr,None) is not False:raise ValueError('probe requires frozen native learning: '+attr)
    split=0.5 if arm=='both' else 1.
    raw=make_drive(packet,g,budget*split,sham=arm=='sham');post=raw if arm in ('post','both','sham') else raw*0
    pre=pre_delta(raw) if arm in ('pre','both') else np.zeros(64)
    def state_hash():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
    baseline=core.export_runtime_state();pin=state_hash();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=clocks()
    rows=[];cleanup=[];post_active=False;column_calls={};pyr_calls={}
    ro=core.dendritic_plateau_readout
    clean=ro.clean_up_stimulus_in_ca3_attractor;seq=core._prepare_language_sequence;tick=core._single_tick_cortical_step
    def clean_wrapper(q,*args,**kw):
        presented=q+q.new_tensor(pre).reshape(q.shape) if arm in ('pre','both') else q
        p,info=clean(presented,*args,**kw)
        cleanup.append(dict(raw=packed(q),presented=packed(presented),result=packed(p),admitted=bool(info),score=float(info[0][0]) if info else None,idx=int(ro.last_top_pole_idx)))
        return p,info
    def seq_wrapper(*args,**kw):
        # The HKB sidecar is activated only after stock clause cleanup.
        nonlocal post_active
        post_active=True
        try:return seq(*args,**kw)
        finally:post_active=False
    def tick_wrapper(*args,**kw):
        if not post_active:raise RuntimeError('unexpected tick outside post-CA3 sequence')
        qualified.validate(memory)
        column_calls.clear();pyr_calls.clear();before=clocks()
        o=tick(*args,**kw);f=o.zone_event_frames[-1];after=clocks()
        if after!=(before[0]+1,before[1]+1):raise RuntimeError('physical clock mismatch')
        active=list(map(int,f.active_zone_ids))
        if set(active)!=set(column_calls) or set(active)!=set(pyr_calls):raise RuntimeError('native route mismatch')
        ch=f.chemistry;chem=None if ch is None else dict(phase=ch.phase,global_state={str(k):float(v) for k,v in ch.global_state.items()})
        source=f.mesh_final_source.detach().cpu().numpy()
        rows.append(dict(tick=int(f.tick_id),clocks=[before,after],input=packed(args[0]),active=active,delivered_configured_ampa=sum(x['drive_mass'] for x in column_calls.values()),columns=dict(column_calls),pyramidal=dict(pyr_calls),spikes=packed(f.spikes_by_zone),mesh=packed(f.mesh_activity),mesh_source=packed(f.mesh_final_source),current_events=int(np.sum(source>=0)),chemistry=chem))
        return o
    try:
        with ExitStack() as stack:
            stack.enter_context(scoped(ro,'clean_up_stimulus_in_ca3_attractor',clean_wrapper))
            stack.enter_context(scoped(core,'_prepare_language_sequence',seq_wrapper))
            stack.enter_context(scoped(core,'_single_tick_cortical_step',tick_wrapper))
            for i,c in enumerate(core.moe_cortex.columns):
                orig=c.step;op=c.pyr.step
                def col_step(*a,_i=i,_orig=orig,**kw):
                    if _i in column_calls or 'role_vsa_basal_drive' in kw:raise RuntimeError('multiple route or existing drive')
                    x=a[0] if a else kw['x_ff'];batch=x.shape[0] if x.ndim==2 else 1
                    d=x.new_tensor(post[_i]).reshape(1,-1).expand(batch,-1)
                    column_calls[_i]=dict(drive_mass=float(d.sum()),drive=packed(d))
                    if arm in ('post','both','sham') and post_active:kw['role_vsa_basal_drive']=d
                    return _orig(*a,**kw)
                def pyr_step(*a,_i=i,_orig=op,**kw):
                    if _i in pyr_calls:raise RuntimeError('multiple pyramidal events')
                    basal=a[0] if a else kw['g_ampa'];o=_orig(*a,**kw)
                    pyr_calls[_i]=dict(basal=packed(basal),v_d=packed(o.v_d),v_a=packed(o.v_a),spikes=packed(o.s))
                    return o
                stack.enter_context(scoped(c,'step',col_step));stack.enter_context(scoped(c.pyr,'step',pyr_step))
            ids=core.encode_text(prompt);q=core.compute_stimulus_vec64(ids)
            final,poles,_=core._prepare_language_query(prompt,q,fast=True,hippocampal_learning_override=False)
        end=clocks()
        if end!=(start[0]+len(rows),start[1]+len(rows)):raise RuntimeError('global clock mismatch')
        qualified.validate(memory)
        result=dict(arm=arm,prompt=prompt,ids=ids,source_pin=packet.source_pin,h_sha=packet.h_sha,source_address=list(qualified.address),source_owner=qualified.owner,memory_generation=qualified.generation,source_pins=qualified.pins,field_mask=qualified.field_mask,g=np.asarray(g).tolist(),budget=float(budget),configured_pre_l1=float(abs(pre).sum()),configured_post_l1=float(post.sum()),physical_ticks=len(rows),start=start,end=end,ca3_selected=list(core.last_selected_ca3_pole_indices),cleanup=cleanup,poles=[packed(p) for p in poles],prepared=packed(final),rows=rows)
    finally:
        core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert state_hash()==pin and clocks()==start
    result['rollback_exact']=True;return result
