import copy
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.resonant import make_drive
if __package__:
    from .evidence_join import Cohort,verify_preparation,LiveJoin,Receipt
else:
    from evidence_join import Cohort,verify_preparation,LiveJoin,Receipt

@pytest.fixture(scope='module')
def setup():
    w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501)
    q=[QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient')) for s in sorted(w.states)]
    return w,m,q,Cohort(m,q[:4],q[4:8],q[8:])


def packed(a):
    a=np.asarray(a);raw=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=raw.hex(),sha=sha256(raw).hexdigest())


def fake_result(q):
    """Generated test vector only: verify_preparation must not register it as live."""
    g=[1.,1.];budget=.4;arm='post';d=make_drive(q.packet,g,budget).astype(np.float32)
    s=np.zeros((2,1,128),np.float32);s[:,0,0]=1
    cols={z:{'drive_mass':float(d[z].sum()),'drive':packed(d[z][None,:])} for z in range(2)}
    pyrs={z:{k:packed(s[z]) for k in ('basal','v_d','v_a','spikes')} for z in range(2)}
    row=dict(tick=1,clocks=[[0,0],[1,1]],input=packed(np.ones((1,64),np.float32)),active=[0,1],delivered_configured_ampa=sum(c['drive_mass'] for c in cols.values()),columns=cols,pyramidal=pyrs,spikes=packed(s),mesh=packed(s),mesh_source=packed(np.array([[0,-1]],np.int64)),current_events=1,chemistry={'phase':'awake','global_state':{'atp_mean':.9,'ado':.1}})
    return dict(arm=arm,prompt='prompt',source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,source_address=list(q.address),source_owner=q.owner,memory_generation=q.generation,source_pins=q.pins,field_mask=q.field_mask,g=g,budget=budget,physical_ticks=1,start=[0,0],end=[1,1],rows=[row],rollback_exact=True)


def check(r,q,m):return verify_preparation(r,q,m,prompt='prompt',g=(1.,1.),budget=.4,arm='post')


def test_cohort_real_sources(setup):
    _,m,q,c=setup
    assert [c.validate(x)[0] for x in q]==['fit']*4+['cal']*4+['held']*4
    with pytest.raises(ValueError):Cohort(m,q[:4],q[:4],q[8:])
    with pytest.raises(ValueError):c.validate(replace(q[0],pins=()))
    with pytest.raises(ValueError):c.validate(replace(q[0],address=q[1].address))


def test_current_revocation():
    w=world(37503,12);m=Memory.acquire(w.body,('sense',),seed=27503)
    q=[QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient')) for s in sorted(w.states)]
    c=Cohort(m,q[:4],q[4:8],q[8:]);w.body.revoke(q[0].pins[0]);
    with pytest.raises(ValueError):c.validate(q[0])


def test_artifact_consistency_not_live(setup):
    _,m,q,c=setup;r=fake_result(q[0]);rows=check(r,q[0],m)
    assert rows[0].zone_spikes==(1,1) and rows[0].mesh_events==1
    with pytest.raises(ValueError):LiveJoin(c,object(),study='x',owner='x')


@pytest.mark.parametrize('bad',['source','generation','h','clock','missing','drive','shape','spike','mesh','mass','chem','roll'])
def test_adversarial_source_and_physical_artifact(setup,bad):
    _,m,q,c=setup;r=fake_result(q[0]);row=r['rows'][0]
    if bad=='source':r['source_pin']='0'*64
    elif bad=='generation':r['memory_generation']='bad'
    elif bad=='h':r['h_sha']='0'*64
    elif bad=='clock':row['clocks'][1]=[1,2]
    elif bad=='missing':row['active']=[0]
    elif bad=='drive':row['columns'][0]['drive']=packed(np.zeros((1,128),np.float32))
    elif bad=='shape':row['input']['shape']=[65]
    elif bad=='spike':row['pyramidal'][0]['spikes']=packed(np.zeros((1,128),np.float32))
    elif bad=='mesh':row['current_events']=2
    elif bad=='mass':row['delivered_configured_ampa']+=.01
    elif bad=='chem':row['chemistry']['global_state']['atp_mean']=1.1
    elif bad=='roll':r['rollback_exact']=False
    with pytest.raises(ValueError):check(r,q[0],m)


def test_replay_and_quality_refusal(setup):
    _,m,q,c=setup; p=q[0]; rows=check(fake_result(p),p,m)
    a=Receipt(0,'study','owner',c.pin,'fit',p.address,p.packet.source_pin,p.packet.h_sha,1,'state','rng',(1.,1.),(0.,0.),'prompt',(1,),'adaptive',(1.,1.),.4,'post',True,rows,'raw')
    b=replace(a,serial=1,route_mode='sham',arm='sham',rows=(replace(rows[0],drives=((0,'sham'),(1,'sham'))),))
    # White-box invariant test, deliberately injected non-live ledger.
    join=LiveJoin.__new__(LiveJoin);join._cohort=c;join._issued={0:a,1:b};join._used=set()
    result=join.compare(p,a,b);assert result.valid and not result.learned_credit
    with pytest.raises(ValueError):join.compare(p,a,b)
    with pytest.raises(ValueError):join.compare(p,a,replace(b,serial=2))


def test_generation_quality_consistency_and_tampering():
    from ziwago.evaluation.native_generation_probe import GenerationCase
    from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
    if __package__:
        from .evidence_join import verify_generation
    else:
        from evidence_join import verify_generation
    case=GenerationCase('source','family','prompt',('answer',))
    ds=[]
    for i,token in enumerate((5,50256)):
        ds.append(dict(eventful=True,vocabulary=50257,raw_eos={'available':True,'winner_token_id':token},argmax=token,selected=token,physical_observation={'tick_before':i,'tick_after':i+1,'frame_ticks':[i+1]}))
    row=dict(case_id='source',family_id='family',native_surface_verified=True,physical_ticks=3,raw_decisions=ds,decision_ids=[5,50256],surface_ids=[5],decision_count=2,finish_reason='learned_eos',observed_output='answer',learned_eos=True,content_exact=True,completed_correct=True,eventless_decisions=0,observed_receipt_sha256='a'*64)
    gen=dict(case_count=1,cases_sha256='c',registered_vocab_count=50257,observed_rollout_receipts_verified=True,native_rollout_policy='raw_argmax_one_beam_no_recovery_no_release',rows=[row],physical_ticks=3)
    r=dict(generation=gen,generation_physical_ticks=3,physical_ticks=1)
    assert verify_generation(r,case,'c',50256)==(1,3,'a'*64)
    for damage in ('quality','eos','vocab','raw','clock','case','ticks'):
        v=copy.deepcopy(r);g=v['generation'];rw=g['rows'][0]
        if damage=='quality':rw['completed_correct']=False
        elif damage=='eos':rw['learned_eos']=False
        elif damage=='vocab':g['registered_vocab_count']=100
        elif damage=='raw':rw['raw_decisions'][0]['selected']=9
        elif damage=='clock':rw['raw_decisions'][0]['physical_observation']['tick_after']=0
        elif damage=='case':rw['case_id']='other'
        elif damage=='ticks':v['generation_physical_ticks']=4
        with pytest.raises(ValueError):verify_generation(v,case,'c',50256)


def test_cross_owner_gain_credit_is_realized_fraction_not_binary_occupancy(setup):
    from fractions import Fraction
    from experiments.knowledge_core_unification.yellow.y426.adaptive_g import Controller,Trial,pin_h
    if __package__:
        from .evidence_join import compare_cross_owner
    else:
        from evidence_join import compare_cross_owner
    _,m,q,c=setup;p=q[0];h=p.packet.h().reshape(-1);rows=check(fake_result(p),p,m)
    controller=Controller(len(h),[1.,1.],study_id='ctrl',observer_key=b'x'*32)
    ta=Trial('left',p.packet.source_pin,p.generation,p.address[1],'pair','state','stim',0,3,1.,0.,pin_h(h))
    tb=replace(ta,owner='right');controller.register_pair(ta,tb)
    controller._W[0,len(h)]=1. # white-box known synthetic calibration
    pa=controller.plan(h,ta,k=2,forced=(0,1));pb=controller.plan(h,tb,k=2,forced=(0,1),mode='sham')
    assert pa.weights!=pb.weights and pa.zones==pb.zones
    def ledger(owner,plan,doses,quality):
        x=Receipt(0,'study',owner,c.pin,'fit',p.address,p.packet.source_pin,p.packet.h_sha,1,'state','rng',(1.,1.),(0.,0.),'prompt',(1,),plan.mode,plan.weights,.4,'post',True,(replace(rows[0],doses=doses,drives=((0,owner),(1,owner))),),'raw',quality,3,'pin',plan.pin)
        j=LiveJoin.__new__(LiveJoin);j._cohort=c;j._issued={0:x};j._used=set();j._captured_plans={0:(controller,plan)};j._core=object();j.owner=owner;j.study='study';return j,x
    left,a=ledger('left',pa,((0,Fraction(3,4)),(1,Fraction(1,4))),1)
    right,b=ledger('right',pb,((0,Fraction(1,4)),(1,Fraction(3,4))),0)
    state=controller.state
    # Synthetic white-box test cannot grant genuine native authority outside capture().
    with pytest.raises(ValueError):compare_cross_owner(left,p,a,right,replace(b,generation_ticks=4))
    result=compare_cross_owner(left,p,a,right,b)
    assert result.learned_credit and result.utility_delta==1 and np.any(np.asarray(result.gain_gradient)) and np.array_equal(controller.state,state)
    np.testing.assert_allclose(result.gain_gradient,np.outer([.5,-.5],pa.feature))
    with pytest.raises(ValueError):compare_cross_owner(left,p,a,right,b)
