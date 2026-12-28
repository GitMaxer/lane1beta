from dataclasses import replace
import pytest
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from tools.probes.zano_research.known_silent_mesh_gap import (
    DECLARATION,DeclaredSilentStep,stage_known_silent_mesh)


def mesh(graph="identity",batch=1):
    m=CorticalSynapticMesh(2,4,seed=19,connections_per_source=1,collect_telemetry=True)
    m.zone_targets.copy_(torch.arange(4).view(1,4,1).expand(2,-1,-1))
    m.recurrent_targets.copy_((torch.arange(4) if graph=="identity" else
                               torch.roll(torch.arange(4),1)).view(4,1))
    if batch!=1:
        m.population_state=torch.zeros(batch,4)
    return m


def pulse(m,tick,zone=0,w=1.):
    x=torch.zeros(2,m.population_state.shape[0],4);x[zone,:,0]=1.
    weights=torch.ones(2);weights[zone]=w
    return m.integrate(x,weights,None,tick,capture_eligibility=True)


def quiet(m,tick):
    return DeclaredSilentStep(tick,torch.zeros(2,m.population_state.shape[0],4),torch.ones(2),None)


def raw(t):
    return t.contiguous().view(torch.uint8)


def snap(m):
    return {k:(raw(v).clone(),id(v),v._version) if isinstance(v,torch.Tensor)
            else dict(v) if isinstance(v,dict) else v for k,v in vars(m).items()}


def assert_unchanged(m,before):
    assert set(vars(m))==set(before)
    for k,v in vars(m).items():
        if isinstance(v,torch.Tensor):
            assert torch.equal(raw(v),before[k][0]) and id(v)==before[k][1] and v._version==before[k][2]
        else: assert v==before[k]


def assert_owner_equal(a,b):
    assert set(vars(a))==set(vars(b))
    for k,v in vars(a).items():
        w=getattr(b,k)
        if isinstance(v,torch.Tensor):
            assert v.dtype==w.dtype and v.shape==w.shape and torch.equal(raw(v),raw(w)),k
            assert v.data_ptr()!=w.data_ptr(),k
        else: assert v==w,k


@pytest.mark.parametrize('graph',['identity','rotation'])
@pytest.mark.parametrize('resume',[2,3,8,24])
@pytest.mark.parametrize('batch',[1,2])
def test_known_silent_stage_exact_native_resume(graph,resume,batch):
    source=mesh(graph,batch);control=mesh(graph,batch)
    pulse(source,1);pulse(control,1)
    before=snap(source);steps=[quiet(source,t) for t in range(2,resume)]
    inputs=[(raw(s.spikes_by_zone).clone(),raw(s.zone_weights).clone(),s.spikes_by_zone._version,s.zone_weights._version) for s in steps]
    for s in steps:control.integrate(s.spikes_by_zone,s.zone_weights,None,s.tick_id)
    stage=stage_known_silent_mesh(source,expected_last_tick=1,resume_tick=resume,
                                 steps=steps,declaration=DECLARATION)
    assert stage.executed_tick_ids==tuple(range(2,resume)) and stage.resume_tick==resume
    assert not stage.historical_observation and not stage.execution_permitted
    assert_unchanged(source,before);assert_owner_equal(stage.mesh,control)
    for s,b in zip(steps,inputs):
        assert torch.equal(raw(s.spikes_by_zone),b[0]) and torch.equal(raw(s.zone_weights),b[1])
        assert (s.spikes_by_zone._version,s.zone_weights._version)==b[2:]
    a,b=pulse(stage.mesh,resume,1,.1),pulse(control,resume,1,.1)
    for k,v in vars(a).items():
        w=getattr(b,k)
        if isinstance(v,torch.Tensor): assert torch.equal(raw(v),raw(w)),k
        else: assert v==w,k
    assert_owner_equal(stage.mesh,control);assert_unchanged(source,before)
    if resume in (8,24):
        assert int(a.final_source[0,0])==1
        jump=mesh(graph,batch);pulse(jump,1)
        assert int(pulse(jump,resume,1,.1).final_source[0,0])==-2


def test_initial_anchor_and_adjacent_empty_are_detached_noops():
    m=mesh();before=snap(m)
    x=stage_known_silent_mesh(m,expected_last_tick=-1,resume_tick=1000,steps=[],declaration=DECLARATION)
    assert x.executed_tick_ids==() and x.mesh.last_tick_id==-1
    assert_owner_equal(m,x.mesh);assert_unchanged(m,before)
    a,b=pulse(x.mesh,1000),pulse(mesh(),1000)
    assert torch.equal(raw(a.activity),raw(b.activity))


@pytest.mark.parametrize('fault',['declaration','wrong_anchor','repeat','backward','bool_tick','missing','reorder','duplicate','unknown_chemistry','nonzero','nan','bad_weights','batch','dtype','too_long','initial_gap','wrong_type','stale_extra','bad_map','unknown_step','aliased_state'])
def test_all_bad_chronology_rejected_before_source_mutation(fault):
    m=mesh();pulse(m,1);steps=[quiet(m,2),quiet(m,3)];kw=dict(expected_last_tick=1,resume_tick=4,steps=steps,declaration=DECLARATION)
    if fault=='declaration':kw['declaration']='unknown'
    elif fault=='wrong_anchor':kw['expected_last_tick']=0
    elif fault=='repeat':kw['resume_tick']=1
    elif fault=='backward':kw['resume_tick']=0
    elif fault=='bool_tick':steps[0]=replace(steps[0],tick_id=True)
    elif fault=='missing':steps.pop()
    elif fault=='reorder':steps.reverse()
    elif fault=='duplicate':steps[1]=steps[0]
    elif fault=='unknown_chemistry':steps[1]=replace(steps[1],chemistry={})
    elif fault=='nonzero':steps[1].spikes_by_zone[0,0,0]=1.
    elif fault=='nan':steps[1].spikes_by_zone[0,0,0]=float('nan')
    elif fault=='bad_weights':steps[1].zone_weights[0]=-1.
    elif fault=='batch':steps[1]=replace(steps[1],spikes_by_zone=torch.zeros(2,2,4))
    elif fault=='dtype':steps[1]=replace(steps[1],spikes_by_zone=torch.zeros(2,1,4,dtype=torch.float64))
    elif fault=='too_long':kw['resume_tick']=10**30
    elif fault=='initial_gap':m=mesh();kw['expected_last_tick']=-1
    elif fault=='wrong_type':kw['steps']=iter(steps)
    elif fault=='stale_extra':m.experimental_field=1
    elif fault=='bad_map':m.recurrent_targets[0,0]=4
    elif fault=='unknown_step':steps[1]={'tick_id':3}
    elif fault=='aliased_state':m.eligibility=m.zone_connection_weights
    before=snap(m)
    with pytest.raises(ValueError):stage_known_silent_mesh(m,**kw)
    assert_unchanged(m,before)


def test_late_invalid_step_performs_no_staged_transitions(monkeypatch):
    m=mesh();pulse(m,1);before=snap(m);calls=[]
    native=CorticalSynapticMesh.integrate
    def observed(self,*args,**kwargs):
        calls.append(self);return native(self,*args,**kwargs)
    monkeypatch.setattr(CorticalSynapticMesh,'integrate',observed)
    steps=[quiet(m,2),replace(quiet(m,3),chemistry={'unknown':True})]
    with pytest.raises(ValueError):
        stage_known_silent_mesh(m,expected_last_tick=1,resume_tick=4,
                                steps=steps,declaration=DECLARATION)
    assert calls==[];assert_unchanged(m,before)


def test_staged_failure_after_a_real_step_cannot_mutate_original(monkeypatch):
    m=mesh();pulse(m,1);before=snap(m);calls=[]
    native=CorticalSynapticMesh.integrate
    def observed(self,*args,**kwargs):
        calls.append(self)
        r=native(self,*args,**kwargs)
        if len(calls)==2:raise RuntimeError('simulated detached execution failure')
        return r
    monkeypatch.setattr(CorticalSynapticMesh,'integrate',observed)
    with pytest.raises(RuntimeError,match='simulated detached'):
        stage_known_silent_mesh(m,expected_last_tick=1,resume_tick=4,
                                steps=[quiet(m,2),quiet(m,3)],declaration=DECLARATION)
    assert len(calls)==2 and all(c is not m for c in calls)
    assert calls[0] is calls[1] and calls[0].last_tick_id==3
    assert_unchanged(m,before)


@pytest.mark.parametrize('seed',[17,53,97])
def test_actual_seeded_sparse_topology_and_signed_zero_steps(seed):
    a=CorticalSynapticMesh(3,8,seed=seed,connections_per_source=2)
    b=CorticalSynapticMesh(3,8,seed=seed,connections_per_source=2)
    x=torch.zeros(3,1,8);x[0,0,2]=1.;x[1,0,5]=1.;w=torch.tensor([.8,.4,.1])
    a.integrate(x,w,None,20);b.integrate(x,w,None,20);before=snap(a)
    steps=[]
    for t in range(21,27):
        zero=torch.zeros_like(x);zero[0,0,2]=-0.
        weights=torch.tensor([0.,.2+t/100.,1.])
        step=DeclaredSilentStep(t,zero,weights,None);steps.append(step)
        b.integrate(zero,weights,None,t)
    out=stage_known_silent_mesh(a,expected_last_tick=20,resume_tick=27,
                                steps=steps,declaration=DECLARATION)
    assert_unchanged(a,before);assert_owner_equal(out.mesh,b)
    for m in (out.mesh,b):m.integrate(x,w,None,27)
    assert_owner_equal(out.mesh,b);assert_unchanged(a,before)
