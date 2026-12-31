"""Near-winner-margin transport and branch-specific transfer of native updates.
Counterfactual clones never feed the live organism.
"""
from contextlib import contextmanager
import copy
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,_project_zonal_events
from ziwago.core.dendrite import DendriticTree
from ..vsa2_stage8.event_credit import local_error
from ..vsa2_stage10.paths import learn as native_learn

def row_delta(w,targets,contrast,pre,sham=False):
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
def margin_scope(core,mode='stock'):
    if mode not in ('stock','margin','slot_sham'):raise ValueError('unknown margin mode')
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate;rows=[]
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
        rows.append(dict(tick=tick_id,eligible=bool(near.any()),near=near,margin=margin,credit=credit,eligibility=eligible,final=final,sample=chemistry.plasticity_at(tick_id) if awake else None,dose=float(d.norm()),mass_error=float(d.sum(1).abs().max()),contacts=int(torch.count_nonzero(d)),source_change=int((out.final_source!=cf.final_source).sum()),l2=float((out.activity-cf.activity).norm())))
        return out
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original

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
def branch_commit(core,events,branches):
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
