"""Near-winner-margin transport and branch-specific transfer of native updates.
Counterfactual clones never feed the live organism.
"""
from contextlib import contextmanager
import copy, random, weakref
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events
from ziwago.core.dendrite import DendriticTree
from ..vsa2_stage8.event_credit import local_error
from ..vsa2_stage10.paths import _readonly, _owner_pin, _rows_pin
from ..vsa2_stage8 import event_credit as ec
from ziwago.organism.trainer_handoff import data_sha256

class _MarginRows(list):
    pass

_LEASES={}

def _validate(core,rows):
    seal=_LEASES.get(id(rows))
    if seal is None or seal[0]() is not rows or seal[1] is not core:
        raise ValueError('exact issued margin capture required')
    if not _readonly(core) or getattr(core,'_evaluation_depth',0) or _owner_pin(core)!=seal[2] or _rows_pin(rows)!=seal[3]:
        _LEASES.pop(id(rows),None);raise ValueError('stale owner or altered margin capture')
    return seal

def _validate_dendrites(core,events):
    seal=ec._SEALS.get(id(events))
    if seal is None or seal[0]() is not events or seal[1] is not core:
        raise ValueError('exact issued dendritic capture required')
    if not _readonly(core) or getattr(core,'_evaluation_depth',0) or _owner_pin(core)!=seal[2] or data_sha256(events)!=seal[3]:
        ec._SEALS.pop(id(events),None);raise ValueError('stale owner or altered dendritic capture')
    return seal

@torch.no_grad()
def commit_joint(core,rows,events,branches,*,sham=False):
    """One owner-local exposure; native proposals and recurrent commit atomic."""
    if type(sham) is not bool or not isinstance(branches,(tuple,list)) or any(type(k) is not int or not 0<=k<7 for k in branches) or len(set(branches))!=len(branches):
        raise ValueError('bounded branch selection')
    if events is None:raise ValueError('joint credit needs exact dendritic capture')
    return _commit(core,rows,events,branches,sham=sham)

@torch.no_grad()
def native_learn(core,rows,*,sham=False):
    if type(sham) is not bool:raise ValueError('explicit bounded sham mode')
    return _commit(core,rows,None,(),sham=sham)[0]

def _commit(core,rows,events,branches,*,sham):
    seal=_validate(core,rows)
    if events is not None:
        _validate_dendrites(core,events)
        if len(rows)!=len(events) or any(r['tick']!=e['tick'] or not torch.equal(r['activity'],e['mesh'][0]) or not torch.equal(r['prior'],e['prior'][0]) or not torch.equal(r['final'],e['final'][0]) for r,e in zip(rows,events,strict=True)):
            raise ValueError('mismatched physical exposure')
    state=core.export_runtime_state();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    _LEASES.pop(id(rows))
    if events is not None:ec._SEALS.pop(id(events))
    m=core.moe_cortex.synaptic_mesh;w=m.recurrent_connection_weights.detach().clone();z=m.zone_connection_weights.detach().clone()
    try:
        # Keep the original branch-specific clone/transplant algorithm, but
        # only after validating and consuming the actual captured evidence.
        b=_branch_apply(core,events,branches) if events is not None else []
        eligible=[r for r in rows if r['eligible'] and bool(r['eligibility'].any()) and bool(r['credit'].any())]
        cs=[]
        for r in rows:r['consumed']=True
        for r in eligible:
            a=r['credit'].clone()
            if sham:
                ix=torch.where(r['final']==-2)[0]
                if len(ix)>1:a[ix]=a[ix].roll(1)
            cs.append(a)
        gain=0.
        if eligible:gain=m.learn(torch.stack(cs),eligibility_by_tick=[torch.zeros_like(z) for r in eligible],recurrent_eligibility_by_tick=[r['eligibility'] for r in eligible],plasticity_by_tick=[r['sample'] for r in eligible],temporal_credit_denominator=len(eligible),task_modulation=1.)
        if not torch.equal(z,m.zone_connection_weights) or not torch.equal(w>0,m.recurrent_connection_weights>0):raise RuntimeError('protected native contact support changed')
        return dict(updates=int(gain>0),delta=float((m.recurrent_connection_weights-w).norm()),receipts=len(eligible)),b
    except BaseException:
        core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        if _owner_pin(core)!=seal[2]:raise RuntimeError('compound native learning rollback failed')
        raise


def row_delta(w,targets,contrast,pre,sham=False):
    if type(sham) is not bool or not all(isinstance(v,torch.Tensor) for v in (w,targets,contrast,pre)) or w.ndim!=2 or not w.numel() or targets.shape!=w.shape or pre.shape!=(len(w),) or contrast.ndim!=1 or not contrast.numel() or targets.dtype!=torch.int64 or w.dtype not in (torch.float32,torch.float64) or contrast.dtype!=w.dtype or pre.dtype!=w.dtype or any(v.device!=w.device for v in (targets,contrast,pre)) or not all(bool(torch.isfinite(v).all()) for v in (w,contrast,pre)) or bool((w<0).any()) or bool((targets<0).any()) or bool((targets>=len(contrast)).any()):
        raise ValueError('finite exact row-balanced contrast')
    support=w>0;signal=contrast[targets]*pre[:,None].clamp(0,1)*support
    signal=(signal-signal.sum(1,keepdim=True)/support.sum(1,keepdim=True).clamp_min(1)*support)
    m=torch.where(support,w,torch.inf).amin(1,keepdim=True);m=torch.where(torch.isfinite(m),m,0.)
    d=.30*m*pre[:,None].clamp(0,1)*signal/signal.abs().amax(1,keepdim=True).clamp_min(1e-12)
    if sham:
        d=d.clone()
        for i in range(len(d)):
            ix=torch.where(support[i])[0]
            if len(ix)>1:d[i,ix]=d[i,ix].roll(1)
    assert bool(((w+d)>=0).all()) and float(d.sum(1).abs().max())<1e-6
    return d

@contextmanager
def margin_scope(core,mode='stock',*,authorize_commit=False):
    if mode not in ('stock','margin','slot_sham'):raise ValueError('unknown margin mode')
    if type(authorize_commit) is not bool or not _readonly(core) or getattr(core,'_evaluation_depth',0):raise RuntimeError('explicit readonly disposable capture')
    if authorize_commit:
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
        if type(core) is not Flat:raise ValueError('actual native owner required')
        for key,seal in tuple(_LEASES.items()):
            if seal[1] is core:_LEASES.pop(key,None)
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate;rows=_MarginRows()
    if getattr(original,'_hmce11',False):raise RuntimeError('nested margin capture')
    def step(m,spikes,zone_weights,chemistry,tick_id,*args,**kw):
        if m is not owner:return original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        w=m.recurrent_connection_weights.detach().clone();before=m.population_state.detach().clone()[0]
        if mode=='stock':
            cf=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
        else:
            cf=original(copy.deepcopy(m),spikes,zone_weights,chemistry,tick_id,*args,**kw)
        p=_project_zonal_events(spikes.float(),m.zone_targets,m.zone_connection_weights,m.connections_per_source)
        za=(p*zone_weights.clamp_min(0).reshape(-1,1,1)*cf.local_chemical_gain.reshape(-1,1,1)*cf.ne_surprise_gain_by_zone.reshape(-1,1,1)*cf.global_release_gain).amax(0)[0]
        rc=torch.zeros_like(before);rc.scatter_add_(0,m.recurrent_targets.reshape(-1),(before[:,None]*w).reshape(-1));rc=cf.recurrent_retention*(.85*before+.15*rc)
        assert torch.allclose(torch.maximum(za,rc).clamp(0,2),cf.activity[0],rtol=1e-4,atol=2e-6)
        margin=(za-rc).abs()/torch.maximum(za,rc).clamp_min(1e-12)
        awake=chemistry is not None and chemistry.phase=='awake'
        near=(za>0)&(rc>0)&(margin<=.25)&awake
        # Current independently arriving zonal evidence, not a held target.
        contrast=(za/za.abs().max().clamp_min(1e-12)-rc/rc.abs().max().clamp_min(1e-12))*near
        d=torch.zeros_like(w) if mode=='stock' or not bool(near.any()) else row_delta(w,m.recurrent_targets,contrast,before,mode=='slot_sham')
        if mode=='stock':out=cf
        else:
            try:
                m.recurrent_connection_weights.copy_(w+d);out=original(m,spikes,zone_weights,chemistry,tick_id,*args,**kw)
            finally:m.recurrent_connection_weights.copy_(w)
        now=out.activity[0].detach().clone();final=out.final_source[0].detach().clone()
        eligible=(before.clamp(0,1)[:,None]*now[m.recurrent_targets]*(final[m.recurrent_targets]==-2)*near[m.recurrent_targets])*(w+d)
        credit=(za/za.abs().max().clamp_min(1e-12)-now/now.abs().max().clamp_min(1e-12))*(final==-2)*near
        rows.append(dict(tick=tick_id,activity=now,prior=before,eligible=bool(near.any()),near=near,margin=margin,credit=credit,eligibility=eligible,final=final,sample=chemistry.plasticity_at(tick_id) if awake else None,dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),contacts=int(torch.count_nonzero(d)),source_change=int((out.final_source!=cf.final_source).sum()),l2=float((out.activity-cf.activity).norm())))
        return out
    step._hmce11=True
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original
    if authorize_commit:
        ticks=[r['tick'] for r in rows]
        if not ticks or any(type(t) is not int for t in ticks) or ticks!=list(range(ticks[0],ticks[-1]+1)) or int(core.chemistry.tick)!=ticks[-1] or int(core.moe_cortex.global_clock_tick)!=ticks[-1] or not _readonly(core):raise RuntimeError('complete contiguous quiescent margin capture required')
        key=id(rows);ref=weakref.ref(rows,lambda _: _LEASES.pop(key,None));_LEASES[key]=(ref,core,_owner_pin(core),_rows_pin(rows))

@contextmanager
def branch_probe(core,enabled):
    """Same-state native dendritic conductance under 20% alpha attenuation."""
    original=DendriticTree.step;ids={id(z.dendrite) for z in core.moe_cortex.columns};records=[]
    def step(d,*args,**kw):
        if id(d) not in ids or not enabled:return original(d,*args,**kw)
        variants=[]
        for k in range(7):
            clone=copy.deepcopy(d);clone.alpha[:,k]*=.8
            kwargs=dict(kw)
            if kwargs.get('plateau_receipt') is not None:kwargs['plateau_receipt']=[]
            variants.append(original(clone,*args,**kwargs).detach().clone())
        out=original(d,*args,**kw)
        records.append([float((out-v).norm()) for v in variants]);return out
    try:DendriticTree.step=step;yield records
    finally:DendriticTree.step=original

@torch.no_grad()
def _branch_apply(core,events,branches):
    """Native learned proposal on clone, transplant selected participating rows.
    Native learner sees unmodified exposure-time branch evidence.
    """
    if any(r.get('branch_consumed') for r in events):raise ValueError('duplicate branch credit')
    updates=[]
    for r in events:
        r['branch_consumed']=True
        for z,col in enumerate(core.moe_cortex.columns):
            a=local_error(r,z)
            if a is None:continue
            ev,error,gate=a;tree=col.dendrite
            allowed=[k for k in branches if bool(((ev['branch'][...,k]>0)|(ev['plateau'][...,k]>0)).any())]
            if not allowed:continue
            donor=copy.deepcopy(tree);value=donor.learn(error=error.to(donor.alpha),x_in=ev['x'].to(donor.w_syn),f_mod=gate,eta=.025,branch_evidence=(ev['branch'].to(donor.alpha),ev['plateau'].to(donor.alpha)))
            before=tree.alpha.clone();wb=tree.w_syn.clone()
            for k in allowed:
                tree.alpha[:,k]=donor.alpha[:,k];tree.w_syn[k]=donor.w_syn[k]
            untouched=[k for k in range(7) if k not in allowed]
            assert torch.equal(before[:,untouched],tree.alpha[:,untouched]) and torch.equal(wb[untouched],tree.w_syn[untouched])
            updates.append(dict(tick=r['tick'],zone=z,branches=allowed,native_proposal=float(value),alpha_delta=float((tree.alpha-before).norm()),synapse_delta=float((tree.w_syn-wb).norm()),chemical_gate=gate))
    return updates
