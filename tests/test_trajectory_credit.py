"""Synthetic contracts; not native utility evidence."""
from types import SimpleNamespace
import pytest,torch
from ziwago.cognition.language.phase_credit import SelfAnchor,RoleCredit,PHASES
from ziwago.cognition.language.trajectory_credit import (Trajectory,RevisionEvidence,release_indices,trajectory_gate,DifferentialMargins)
from ziwago.cortex.spiking_language import _update_projector

A=('lab','north',7,'sense','agent','a','patient');B=(*A[:5],'b',A[-1]);R=RoleCredit((0.,1.,0.),(0.,1.,0.),1,1)

def t(key,address=A,proof='old',w=(0,1,4),m=(0.,1.,0.)):
    return Trajectory(key,address,proof,tuple(SelfAnchor(torch.eye(6)[i],j,1.,PHASES[i],m) for i,j in enumerate(w)))


def evidence(address=A):return RevisionEvidence(address,'old','new','h','relation',2,.4)


def test_release_is_address_role_phase_and_old_proof_local():
    z=[t('x'),t('y',B),t('z',proof='new'),t('no',m=(1.,0.,0.))]
    k=dict(phase='continuation',live_role=R,live_address=A,live_carrier='h')
    assert release_indices(z,evidence(),**k)==(1,)
    for overrides in ({'live_address':B},{'phase':'closure'},{'live_carrier':'wrong'},{'live_role':RoleCredit((0.,1.,0.),(0.,0.,0.),1,0)}):
        assert release_indices(z,evidence(),**(k|overrides))==()
    with pytest.raises(ValueError):RevisionEvidence(A,'old','new','h','relation',1,.4)


def test_gate_only_released_concordant_continuation_can_change():
    before=[t('x'),t('y'),t('z',B)];after=[t('x',proof='new',w=(0,2,4)),t('y',proof='new',w=(0,2,4)),t('z',B)]
    assert not trajectory_gate(before,after)['accepted']
    assert trajectory_gate(before,after,[('x',1),('y',1)])['accepted']
    assert not trajectory_gate(before,after,[('x',1)])['accepted']
    assert not trajectory_gate(before,after[:1])['accepted']
    wrong=[t('x',w=(0,2,4)),t('y'),t('z',B)]
    assert trajectory_gate(before,wrong,[('x',1)])['reason']=='uncorroborated_replacement'
    wrong=[t('x',w=(2,1,4)),t('y'),t('z',B)]
    assert not trajectory_gate(before,wrong,[('x',0)])['accepted']


@pytest.mark.parametrize('seed',[31,37,43,47])
def test_differential_full_vocab_feasibility(seed):
    rg=torch.Generator().manual_seed(seed);W=torch.randn(32,2048,generator=rg)*.03
    loop=SimpleNamespace(w_projector=W,token_ids=list(range(W.shape[1])));o=SimpleNamespace(spiking_language_loop=loop)
    aa=[]
    for i in range(6):
        x=torch.randn(32,generator=rg);s=torch.topk(x@W,2);aa.append(SelfAnchor(x,int(s.indices[0]),float(s.values[0]-s.values[1]),PHASES[i%3],(0.,.1,.2)))
    guard=DifferentialMargins(o,[Trajectory('a',A,'old',tuple(aa[:3])),Trajectory('b',B,'old',tuple(aa[3:]))]);
    for i in range(4):
        x=torch.randn(32,generator=rg);e=-torch.softmax(x@W,0);e[int(torch.randint(W.shape[1],(1,),generator=rg))]+=1
        z,d=guard.direction(W,x,e,.2,PHASES[i%3],R);assert z.norm()<=x.norm()+2e-6 and d['protected']==6
        _update_projector(W,z,e,.2);assert all(m>=f-guard.tolerance for m,f in zip(guard.current_margins(W),d['floors']))


def test_differential_keeps_unconstrained_residual_and_backoff():
    W=torch.zeros(6,5);W[0,0]=W[1,1]=W[2,4]=1.;o=SimpleNamespace(spiking_language_loop=SimpleNamespace(w_projector=W,token_ids=list(range(5))))
    g=DifferentialMargins(o,[t('x')],scale=.25);x=torch.tensor([1.,1.,1.,1.,0.,0.]);e=torch.tensor([-.2,-.4,.8,0.,-.2]);z,d=g.direction(W,x,e,1.,'continuation',R)
    assert z[3]==.25 and z.norm()<=x.norm()*.25+1e-6;assert not d['released']
    with pytest.raises(ValueError):g.direction(W.clone(),x,e,1.,'continuation',R)


def test_differential_does_not_shrink_unconflicted_protected_component():
    from ziwago.cognition.language.phase_credit import EndogenousMargins
    W=torch.zeros(6,5);W[0,0]=W[1,1]=W[2,4]=1.;o=SimpleNamespace(spiking_language_loop=SimpleNamespace(w_projector=W,token_ids=list(range(5))))
    trajectory=t('x');g=DifferentialMargins(o,[trajectory]);old=EndogenousMargins(o,trajectory.anchors)
    x=torch.tensor([1.,1.,0.,1.,0.,0.]);e=torch.tensor([-.7,.8,-.1,0.,0.]);z,d=g.direction(W,x,e,1.,'onset',R);v,_=old.direction(W,x,e,1.,'onset',R)
    assert z[1]>v[1]+.5 and z[1]>.99 and abs(float(z[3])-1)<1e-6
    _update_projector(W,z,e,1.);assert all(m>=f-g.tolerance for m,f in zip(g.current_margins(W),d['floors']))


def test_factual_receipt_without_live_port_cannot_release():
    W=torch.zeros(6,5);W[0,0]=W[1,1]=W[2,4]=1.;o=SimpleNamespace(spiking_language_loop=SimpleNamespace(w_projector=W,token_ids=list(range(5))))
    g=DifferentialMargins(o,[t('x')],evidence=evidence(),live_address=A,live_carrier='h')
    _,d=g.direction(W,torch.ones(6),torch.tensor([-.1,-.2,.3,0.,0.]),.2,'continuation',R)
    assert not d['release_authority_live'] and not d['released'] and d['protected']==3
