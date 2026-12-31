"""Opt-in causal competition and delayed local learning on the actual owner.

No new source winners, spikes or tokens are manufactured. The original Mesh
integrator receives a transient bounded retention scalar and is called once.
Only real final winners can authorize native delayed DendriticTree.learn.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math,weakref
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events,_zonal_winner_eligibility

@dataclass(frozen=True)
class Policy:
    drop:float=.30
    fixed:float=1.
    def __post_init__(self):
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.drop,self.fixed)) or not 0<=self.drop<=.35 or not 1-self.drop<=self.fixed<=1:raise ValueError('bounded recurrence policy')

@torch.no_grad()
def innovation(spikes,weights,prior,mesh):
    p=_project_zonal_events(spikes.float(),mesh.zone_targets,mesh.zone_connection_weights,mesh.connections_per_source)
    p=(p*weights.clamp_min(0).reshape(-1,1,1)).amax(0)
    if not bool(p.any()) or not bool(prior.any()):return 0.,False
    a=p.flatten();b=prior.flatten()
    novelty=1-float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-12))
    return max(0.,min(1.,novelty)),True

@torch.no_grad()
def eligibility(mesh,spikes,final):
    """Current same-tick sparse transpose; never the decayed past trace."""
    if spikes.ndim!=3 or spikes.shape[1]!=1 or final.shape!=(1,spikes.shape[-1]):raise ValueError('single actual physical exposure')
    edge=_zonal_winner_eligibility(spikes,final,mesh.zone_targets,mesh.zone_connection_weights)
    mass=edge.sum(-1)
    if bool((mass[spikes[:,0]<=0]!=0).any()):raise RuntimeError('silent source received credit')
    return mass

class _CapturedEvents(list):
    """List-compatible diagnostic rows; owner lease stays in the module registry."""

_SEALS={}

def _readonly(core):
    return not any((core.learning_enabled,core.life.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled))

def _owner_pin(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))

@contextmanager
def scope(core,mode,policy=Policy(),*,capture_credit=False,authorize_commit=False):
    """Scoped class hooks for one disposable owner; not concurrent production API."""
    if mode not in ('stock','adaptive','fixed'):raise ValueError('mode')
    if type(policy) is not Policy or type(capture_credit) is not bool or type(authorize_commit) is not bool:raise ValueError('explicit bounded scope policy')
    if not _readonly(core):raise RuntimeError('use explicit isolated delayed credit only')
    if authorize_commit:
        from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
        if type(core) is not Flat:raise ValueError('learning capture requires the actual disposable Flat owner')
        if getattr(core,'_evaluation_depth',0):raise RuntimeError('no delayed writes from an evaluation transaction')
        # A newer capture supersedes an unconsumed receipt on this owner.
        for key,seal in tuple(_SEALS.items()):
            if seal[1] is core:_SEALS.pop(key,None)
    dendrites=tuple(c.dendrite for c in core.moe_cortex.columns);ids={id(d):i for i,d in enumerate(dendrites)};mesh=core.moe_cortex.synaptic_mesh
    d0=DendriticTree.step;m0=CorticalSynapticMesh.integrate
    if getattr(d0,'_hmce8',False) or getattr(m0,'_hmce8',False):raise RuntimeError('nested experimental scope')
    dend=[];events=_CapturedEvents();offset=0
    def dstep(d,x_in,*args,**kwargs):
        g=d0(d,x_in,*args,**kwargs)
        if id(d) in ids:
            clone=lambda x:x.detach().clone()
            dend.append(dict(zone=ids[id(d)],x=clone(x_in),branch=clone(d._last_branch_act),plateau=clone(d._last_on),prediction=clone(d.somatic_prediction())))
        return g
    def mstep(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs):
        nonlocal offset
        if m is not mesh:return m0(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs)
        before=m.population_state.detach().clone()
        nov,eligible=innovation(spikes_by_zone,zone_weights,before,m)
        factor=1. if not eligible or mode=='stock' else 1-policy.drop*nov if mode=='adaptive' else policy.fixed
        if chemistry is None or chemistry.phase!='awake':factor=1.
        original=m.base_retention
        try:
            m.base_retention=original*factor
            if capture_credit:
                if args:raise RuntimeError('explicit native capture keyword required')
                kwargs['capture_eligibility']=True
            out=m0(m,spikes_by_zone,zone_weights,chemistry,tick_id,*args,**kwargs)
        finally:m.base_retention=original
        own=dend[offset:];offset=len(dend)
        if len({r['zone'] for r in own})!=len(own):raise RuntimeError('ambiguous dendritic exposure clock')
        mass=eligibility(m,spikes_by_zone.detach().float(),out.final_source)
        actual=out.final_source.detach().clone();raw=out.winner_zone.detach().clone();spikes=spikes_by_zone.detach().clone()
        states=chemistry.zone_state.detach().clone() if chemistry is not None else None
        ch=dict(chemistry.global_state) if chemistry is not None else {}
        events.append(dict(tick=tick_id,mode=mode,novelty=nov,eligible=eligible,factor=factor,retention=out.recurrent_retention,
            dend=own,spikes=spikes,final=actual,raw=raw,mass=mass.detach().clone(),mesh=out.activity.detach().clone(),
            prior=before,zone_weights=zone_weights.detach().clone(),zone_state=states,chemical=ch,
            awake=chemistry is not None and chemistry.phase=='awake'))
        return out
    dstep._hmce8=mstep._hmce8=True
    try:
        DendriticTree.step=dstep;CorticalSynapticMesh.integrate=mstep
        yield events
    finally:DendriticTree.step=d0;CorticalSynapticMesh.integrate=m0
    # Only a successfully completed, explicitly writable disposable capture
    # issues a single-use owner-local lease. Ordinary diagnostic lists and
    # copied/edited receipt dictionaries are not accepted as learning evidence.
    if authorize_commit:
        ticks=[r['tick'] for r in events]
        if not ticks or any(type(t) is not int for t in ticks) or ticks!=list(range(ticks[0],ticks[-1]+1)):
            raise RuntimeError('complete contiguous physical learning capture required')
        if int(core.chemistry.tick)!=ticks[-1] or int(core.moe_cortex.global_clock_tick)!=ticks[-1] or not _readonly(core):
            raise RuntimeError('quiescent captured owner boundary required')
        key=id(events);ref=weakref.ref(events,lambda _: _SEALS.pop(key,None))
        _SEALS[key]=(ref,core,_owner_pin(core),data_sha256(events))

@torch.no_grad()
def local_error(row,zone,*,sham=False):
    sp=row['spikes'][zone,0].float();mass=row['mass'][zone].float()
    d=next((x for x in row['dend'] if x['zone']==zone),None)
    if d is None or not row['awake'] or row['zone_state'] is None or not bool(mass.any()):return None
    if not bool((mass[sp<=0]==0).all()):raise RuntimeError('credit cannot follow a silent sender')
    prediction=d['prediction'].reshape(-1).float()
    if prediction.shape!=sp.shape:raise RuntimeError('local soma geometry')
    # Native sigmoid prediction residual, scaled by the actual mass of
    # current winning sparse edges. No semantic label/target token enters.
    e=(sp.clamp(0,1)-prediction)*mass.clamp(0,1)
    if sham:
        ix=torch.nonzero(sp>0,as_tuple=False).reshape(-1)
        if len(ix)>1:
            e=e.clone();e[ix]=e[ix].roll(1)
    atp,ado,_=row['zone_state'][zone].tolist();da=float(row['chemical'].get('da_phasic',0.))
    gate=max(0.,min(1.,atp))*1/(1+(max(0.,ado)/.35)**2)*max(.25,min(1.5,1+da))
    if not math.isfinite(gate) or gate<=0 or not bool(e.any()):return None
    return d,e.unsqueeze(0),gate

@torch.no_grad()
def commit(core,events,*,sham=False,eta=.025):
    """Consume exact exposures once, use the native delayed learning API.

    This is explicit local experimental training, not an online lifecycle
    activation. No externally invented branch activity is accepted.
    """
    seal=_SEALS.get(id(events))
    if seal is None or seal[0]() is not events or seal[1] is not core:
        raise ValueError('exact issued owner-local learning capture required')
    if not _readonly(core) or getattr(core,'_evaluation_depth',0) or _owner_pin(core)!=seal[2] or data_sha256(events)!=seal[3]:
        _SEALS.pop(id(events),None)
        raise ValueError('stale owner or altered captured event credit')
    ticks=[r['tick'] for r in events]
    if ticks!=sorted(set(ticks)) or any(r.get('consumed') for r in events):raise ValueError('stale or duplicate event credit')
    if type(eta) not in (float,int) or not math.isfinite(eta) or not 0<eta<=.025 or type(sham) is not bool:raise ValueError('bounded credit policy')
    prepared=[]
    for r in events:
        for z in range(len(core.moe_cortex.columns)):
            a=local_error(r,z,sham=sham)
            if a is not None:prepared.append((z,*a))
    # All receipts consumed before learning, including no-event exposures.
    _SEALS.pop(id(events))
    for r in events:r['consumed']=True
    result=[]
    # Native learn stages each individual tree update, but a multi-tree batch
    # was previously only partially atomic. Restore the exact affected fields
    # on any exception; the receipt remains consumed and cannot be retried.
    owners={z:core.moe_cortex.columns[z].dendrite for z,d,e,gate in prepared}
    fields=('alpha','w_syn','last_somatic_fep_error','last_somatic_fep_error_available')
    backups={z:{k:getattr(t,k) for k in fields} for z,t in owners.items()}
    try:
        for z,d,e,gate in prepared:
            tree=owners[z]
            value=tree.learn(error=e.to(tree.alpha),x_in=d['x'].to(tree.w_syn),f_mod=gate,eta=eta,
                branch_evidence=(d['branch'].to(tree.alpha),d['plateau'].to(tree.alpha)))
            result.append(dict(zone=z,error_l2=float(e.norm()),gate=gate,native_update=float(value)))
    except BaseException:
        for z,t in owners.items():
            for k,v in backups[z].items():setattr(t,k,v)
        raise
    return result
