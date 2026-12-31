"""Path-local transient transport and event-qualified native plasticity.

No structural insertion, no forced spikes, no new knowledge identity.
Training uses actual within-tick recurrent eligibility and measured chemistry.
"""
from contextlib import contextmanager
import copy,weakref,random
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

def normalized(x):
    return x / x.abs().sum().clamp_min(1e-12)

def delta_for(weights,targets,trace,age,*,sham=False):
    """Row-balanced redistribution on existing contacts; equal-dose slot sham."""
    if (type(age) is not int or age not in (0,1) or type(sham) is not bool
            or not all(isinstance(v,torch.Tensor) for v in (weights,targets,trace))):
        raise ValueError('bounded path transport inputs')
    if (weights.ndim!=2 or not weights.numel() or targets.shape!=weights.shape or trace.shape!=(len(weights),)
            or weights.device!=targets.device or weights.device!=trace.device
            or weights.dtype not in (torch.float32,torch.float64) or trace.dtype!=weights.dtype
            or targets.dtype!=torch.int64 or not bool(torch.isfinite(weights).all())
            or not bool(torch.isfinite(trace).all()) or bool((weights<0).any())
            or bool((trace.abs()>1).any()) or bool((targets<0).any()) or bool((targets>=len(trace)).any())):
        raise ValueError('exact finite sparse path and contrast geometry')
    support=weights>0
    signal=trace[targets]*trace.abs()[:,None]
    signal=signal.clamp(-1,1)*support
    signal=(signal-(signal.sum(1,keepdim=True)/support.sum(1,keepdim=True).clamp_min(1))*support)
    # Normalize per-row maximum only when nonzero, preserve relative strength.
    mx=signal.abs().amax(1,keepdim=True)
    # Bound to <=20% of smallest active contact; rotation preserves support and dose.
    minimum=torch.where(support,weights,torch.inf).amin(1,keepdim=True)
    minimum=torch.where(torch.isfinite(minimum),minimum,0.)
    strength=(trace.abs()[:,None]).clamp(0,1)
    d=.20*(.65**age)*minimum*strength*signal/mx.clamp_min(1e-12)
    if sham:
        d=d.clone()
        for i in range(len(d)):
            ix=torch.where(support[i])[0]
            if len(ix)>1:d[i,ix]=d[i,ix].roll(1)
    assert bool(((weights+d)>=0).all()) and float(d.sum(1).abs().max())<1e-6
    return d

class _PathRows(list):
    """List-compatible diagnostics; issued capture identity stays local."""

_LEASES={}

def _readonly(core):
    return not any((core.learning_enabled,core.life.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled))

def _owner_pin(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))

def _rows_pin(rows):
    return data_sha256([{k:(vars(v) if k=='sample' and v is not None else v) for k,v in row.items()} for row in rows])

@contextmanager
def paths(core,mode='local',*,authorize_commit=False):
    """Temporary per-edge change during subsequent silent native ticks only."""
    if mode not in ('local','sham','stock'):raise ValueError('mode')
    if type(authorize_commit) is not bool or not _readonly(core):raise RuntimeError('read-only disposable trial')
    if authorize_commit:
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
        if type(core) is not Flat or getattr(core,'_evaluation_depth',0):raise RuntimeError('explicit actual disposable owner outside evaluation')
        for key,seal in tuple(_LEASES.items()):
            if seal[1] is core:_LEASES.pop(key,None)
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate
    if getattr(original,'_hmce10_paths',False):raise RuntimeError('nested path transport')
    trace=None;goal=None;source_tick=None;age=0;last=None;rows=_PathRows()
    def step(m,spikes,zone_weights,chemistry,tick_id,*args,**kw):
        nonlocal trace,goal,source_tick,age,last
        if m is not owner:return original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        if type(tick_id) is not int or tick_id<1 or (last is not None and tick_id!=last+1):raise ValueError('nonconsecutive receipt')
        last=tick_id;prior=m.population_state.detach().clone()[0];awake=chemistry is not None and chemistry.phase=='awake';incoming=bool(spikes.any())
        if not awake or incoming or not bool(prior.any()) or age>=2:trace=goal=source_tick=None;age=0
        base=m.recurrent_connection_weights.detach().clone();d=torch.zeros_like(base)
        eligible=trace is not None
        if eligible and mode!='stock':d=delta_for(base,m.recurrent_targets,trace,age,sham=mode=='sham')
        # Same-state stock counterfactual, with exact same native presynaptic input.
        cf=None
        if bool(d.any()):
            clone=copy.deepcopy(m)
            cf=original(clone,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        try:
            m.recurrent_connection_weights.copy_(base+d)
            out=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        finally:m.recurrent_connection_weights.copy_(base)
        current=out.activity.detach().clone()[0];winner=out.final_source.detach().clone()[0]
        # Actual connected pre-post receipt, not the decayed recurrent eligibility matrix.
        rec=(prior.clamp(0,1)[:,None]*current[m.recurrent_targets]*(winner[m.recurrent_targets]==-2))*(base+d)
        credit=torch.zeros_like(current);sample=None
        if eligible:
            # Compare actual subsequent recurrence with the real earlier event.
            credit=(goal-current/current.abs().max().clamp_min(1e-12)).clamp(-1,1)
            credit=credit*(winner==-2)
            sample=chemistry.plasticity_at(tick_id);age+=1
        rows.append(dict(tick=tick_id,source_tick=source_tick,eligible=eligible,awake=awake,incoming=incoming,age=age,
            activity=current,final=winner,prior=prior,eligibility=rec,credit=credit,sample=sample,
            dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),changed_contacts=int(torch.count_nonzero(d)),
            counterfactual_l2=0. if cf is None else float((out.activity-cf.activity).norm()),
            counterfactual_sources=0 if cf is None else int((out.final_source!=cf.final_source).sum())))
        if incoming and awake and bool((winner>=0).any()) and bool(prior.any()):
            goal=current*(winner>=0);goal=goal/goal.abs().max().clamp_min(1e-12)
            prior_norm=prior/prior.abs().max().clamp_min(1e-12)
            trace=(goal-prior_norm).clamp(-1,1);source_tick=tick_id;age=0
            if not bool(trace.any()):trace=goal=source_tick=None
        return out
    step._hmce10_paths=True
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original
    if authorize_commit:
        ticks=[r['tick'] for r in rows]
        if not ticks or ticks!=list(range(ticks[0],ticks[-1]+1)) or int(core.chemistry.tick)!=ticks[-1] or int(core.moe_cortex.global_clock_tick)!=ticks[-1] or not _readonly(core):
            raise RuntimeError('complete contiguous quiescent path capture required')
        key=id(rows);ref=weakref.ref(rows,lambda _: _LEASES.pop(key,None))
        _LEASES[key]=(ref,core,_owner_pin(core),_rows_pin(rows))

@torch.no_grad()
def learn(core,rows,*,sham=False,dendrite_events=None):
    """One-shot native recurrent and optional same-exposure dendritic credit.

    Capture authority is owner-local, not external cryptographic provenance.
    Validate both exposures at the unchanged owner. Commit dendrites before any
    recurrent mutation (Wave19's sealed Stage8 must see its exact owner pin).
    The compound operation is all-or-nothing on affected native state.
    """
    seal=_LEASES.get(id(rows))
    if seal is None or seal[0]() is not rows or seal[1] is not core:raise ValueError('exact issued owner-local path capture required')
    if (not _readonly(core) or getattr(core,'_evaluation_depth',0) or _owner_pin(core)!=seal[2] or _rows_pin(rows)!=seal[3]):
        _LEASES.pop(id(rows),None);raise ValueError('stale owner or altered path capture')
    if type(sham) is not bool or any(r.get('consumed') for r in rows):raise ValueError('bounded one-shot path credit')
    if dendrite_events is not None:
        if sham or len(dendrite_events)!=len(rows):raise ValueError('matching actual local dendritic capture required')
        for r,e in zip(rows,dendrite_events,strict=True):
            if (r['tick']!=e['tick'] or not torch.equal(r['activity'],e['mesh'][0])
                    or not torch.equal(r['final'],e['final'][0]) or not torch.equal(r['prior'],e['prior'][0])):
                raise ValueError('path/dendrite exposure mismatch')
    m=core.moe_cortex.synaptic_mesh
    eligible=[r for r in rows if r['eligible'] and bool(r['eligibility'].any()) and bool(r['credit'].any())]
    cs=[]
    for r in eligible:
        a=r['credit'].clone()
        if sham:
            ix=torch.where(r['final']==-2)[0]
            if len(ix)>1:a[ix]=a[ix].roll(1)
        cs.append(a)
    # Full owner snapshot is required because the two native learning APIs
    # may change both weights and telemetry. A failed operation is consumed.
    state=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();before_pin=seal[2]
    _LEASES.pop(id(rows))
    for r in rows:r['consumed']=True
    before=m.recurrent_connection_weights.clone();z=m.zone_connection_weights.clone();du=[]
    try:
        if dendrite_events is not None:
            from ..vsa2_stage8.event_credit import commit
            du=commit(core,dendrite_events)
        gain=0.
        if eligible:
            gain=m.learn(torch.stack(cs),eligibility_by_tick=[torch.zeros_like(z) for r in eligible],
               recurrent_eligibility_by_tick=[r['eligibility'] for r in eligible],plasticity_by_tick=[r['sample'] for r in eligible],
               temporal_credit_denominator=len(eligible),task_modulation=1.)
        if not torch.equal(z,m.zone_connection_weights) or not torch.equal(before>0,m.recurrent_connection_weights>0):
            raise RuntimeError('native recurrent update changed protected support')
        return dict(updates=int(gain>0),delta=float((m.recurrent_connection_weights-before).norm()),receipts=len(eligible),dendritic_credit=du)
    except BaseException:
        core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        if _owner_pin(core)!=before_pin:raise RuntimeError('compound native learning rollback failed')
        raise
