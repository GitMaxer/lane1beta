"""Synthetic contract tests only; native qualification lives in nkb4_phase."""
from types import SimpleNamespace
import pytest
import torch
from ziwago.cognition.language.phase_credit import (
    SelfAnchor,NativeObservation,EndogenousMargins,RoleCredit,role_credit,
    self_anchors,phase_plasticity,PHASES)
from ziwago.cortex.spiking_language import _update_projector


def owner_fixture():
    W=torch.tensor([[1.,0.,-.25,-.2,0.],[0.,1.,-.3,0.,-.2],[0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.]])
    class Loop:
        def learn(self,*a,**kw):return {'updated':False}
    loop=Loop();loop.w_projector=W;loop.token_ids=list(range(W.shape[1]));loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True
    owner=SimpleNamespace(spiking_language_loop=loop,eos_token_id=4)
    x=torch.eye(4);a=SelfAnchor(x[0],0,1.,'onset',(1.,0.,0.));b=SelfAnchor(x[1],1,1.,'continuation',(0.,1.,0.))
    return owner,loop,a,b


def test_guard_preserves_every_competitor_and_allows_free_component():
    owner,loop,a,b=owner_fixture();g=EndogenousMargins(owner,[a,b]);W=loop.w_projector
    x=torch.tensor([1.,0.,1.,0.]);e=torch.tensor([-.2,-.25,-.1,.8,-.25]);r=RoleCredit((1.,0.,0.),(1.,0.,0.),1,1)
    z,d=g.direction(W,x,e,1.,'onset',r);assert 0<d['alpha']<1 and z[2]==1
    assert d['ratios']==pytest.approx([0.99,.80]);before=W.clone();_update_projector(W,z,e,1.)
    after=g.current_margins(W);assert all(v>=f-g.tolerance for v,f in zip(after,d['floors']))
    assert W[2,3]>before[2,3] and torch.equal(W[3],before[3]);assert after[0]>0
    # The initially lower-scoring competitor, not just the runner-up, is constrained.
    raw=x@W;assert float(raw[3]-raw[0])>float((x@before)[3]-(x@before)[0])


def test_phase_and_role_conditioned_trust_is_not_a_global_gain():
    o,l,a,b=owner_fixture();g=EndogenousMargins(o,[a,b]);x=torch.tensor([1.,0.,1.,0.]);e=torch.tensor([-.4,0.,0.,.4,0.])
    r=RoleCredit((1.,0.,0.),(1.,0.,0.),1,1);u,d=g.direction(l.w_projector,x,e,1.,'onset',r)
    v,s=g.direction(l.w_projector,x,e,1.,'onset',r,sham=True)
    assert d['phase_used']=='onset' and s['phase_used']=='continuation' and d['alpha']<s['alpha']
    assert u[2]==v[2]==1 and not torch.equal(u,v)
    untagged=RoleCredit((1.,0.,0.),(0.,0.,0.),1,0)
    _,j=g.direction(l.w_projector,x,e,1.,'onset',untagged);assert j['ratios'][0]<d['ratios'][0]


def test_no_invented_margin_recovery_when_old_anchor_already_degraded():
    o,l,a,b=owner_fixture();g=EndogenousMargins(o,[a,b]);W=l.w_projector;W[0,0]=.1
    x=torch.tensor([1.,0.,1.,0.]);e=torch.tensor([-.5,.5,0.,0.,0.]);r=RoleCredit((0.,0.,0.),(0.,0.,0.),0,0)
    z,d=g.direction(W,x,e,1.,'onset',r);_update_projector(W,z,e,1.)
    assert g.current_margins(W)[0]>=d['before'][0]-3*g.tolerance
    assert d['ratios'][0]==pytest.approx(.95)


def test_role_credit_same_tick_tagged_only():
    def r(t,z,role,dose):return {'tick':t,'zone':z,'kind':role,'dose':dose,'base':'a','afferent':'b'}
    w={'role_addressed':True,'position':0,'start':9,'ticks':2,'deliveries':[r(10,0,'object',.1),r(11,1,'relation',.2)]}
    q=role_credit(w,(10,11),{(10,0):(2,4),(11,0):(2,4)});assert q.delivered==pytest.approx((.1,.2,0.));assert q.eligible==pytest.approx((.05,0.,0.)) and q.tagged==1
    with pytest.raises(ValueError):role_credit(w,(11,12),{})
    w['deliveries'].append(r(10,0,'context',.1))
    with pytest.raises(ValueError):role_credit(w,(10,11),{})


def test_self_anchor_rejects_early_eos_or_external_winner():
    o,l,a,b=owner_fixture();l.w_projector[2,4]=1.;obs=[];ww=[]
    for i,(x,w) in enumerate([(a.coordinate,0),(b.coordinate,1),(torch.eye(4)[2],4)]):
        obs.append(NativeObservation(x,w,1.,True,i==0,(i+1,),{(i+1,0):(1,2)}))
        ww.append(dict(role_addressed=True,position=i,start=i,ticks=1,deliveries=[dict(tick=i+1,zone=0,kind='object',dose=.1,base='a',afferent='b')]))
    q=self_anchors(o,obs,ww,[0,1,4]);assert [r.phase for r in q]==list(PHASES)
    assert self_anchors(o,obs,ww,[0,2,4])==()
    assert self_anchors(o,obs[:1],ww[:1],[4])==()
    assert self_anchors(o,obs,ww,[0,1,3])==()


def test_guard_rejects_foreign_projector_and_no_native_session():
    o,l,a,b=owner_fixture();g=EndogenousMargins(o,[a,b]);r=RoleCredit((0.,0.,0.),(0.,0.,0.),0,0)
    with pytest.raises(ValueError):g.direction(l.w_projector.clone(),torch.ones(4),torch.zeros(5),1.,'onset',r)
    old=type(l).learn
    with pytest.raises(ValueError):
        with phase_plasticity(o,g,'phase_guard'):
            l.learn(object(),1)
    assert type(l).learn is old and l.representation_updates_enabled and l.mesh_synapse_updates_enabled
    with pytest.raises(ValueError):EndogenousMargins(o,[SelfAnchor(a.coordinate,2,1.,'onset',(1.,0.,0.))])


@pytest.mark.parametrize('seed',[31,37,43,47])
def test_random_full_competitor_constraints(seed):
    g=torch.Generator().manual_seed(seed);W=torch.randn(24,1024,generator=g)*.03
    loop=SimpleNamespace(w_projector=W,token_ids=list(range(W.shape[1])))
    owner=SimpleNamespace(spiking_language_loop=loop);anchors=[]
    for i in range(6):
        x=torch.randn(24,generator=g);scores=x@W;t=torch.topk(scores,2)
        anchors.append(SelfAnchor(x,int(t.indices[0]),float(t.values[0]-t.values[1]),PHASES[i%3],(0.,.1,.2)))
    guard=EndogenousMargins(owner,anchors);role=RoleCredit((0.,.2,.3),(0.,.1,.2),2,2)
    for k in range(3):
        x=torch.randn(24,generator=g);e=-torch.softmax(x@W,0);e[int(torch.randint(W.shape[1],(1,),generator=g))]+=1
        z,d=guard.direction(W,x,e,.2,PHASES[k],role);_update_projector(W,z,e,.2)
        assert all(m>=f-guard.tolerance for m,f in zip(guard.current_margins(W),d['floors']))
        assert z.norm()<=x.norm()+1e-6
