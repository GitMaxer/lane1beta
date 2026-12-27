"""Contract checks for an offline full-vocabulary native diagnostic, no G3."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_full_vocab_retention import (
    centered_ridge,frozen_competitor_fit,observe_windows,verify_window_receipt,
    generation,training_arrays,rank_metrics,summarize,
)


def test_centered_folded_matches_native_full_registered_projection():
    g=torch.Generator().manual_seed(7)
    anchor=torch.randn(6,19,generator=g)
    x=torch.randn(12,6,generator=g)
    ids=tuple(range(100,119));labels=tuple(ids[i%3] for i in range(len(x)))
    owner=SimpleNamespace(token_ids=list(ids),w_projector=anchor.clone())
    fit=LocalProjector(x.shape[1],ids,ridge=.1)
    fit.observe_batch(x,torch.tensor(labels),torch.ones(len(labels),dtype=torch.bool))
    fit.commit(owner,require_full_support=False)
    folded,active,detail=centered_ridge(anchor,x,labels,ids)
    torch.testing.assert_close(folded,owner.w_projector,atol=1e-7,rtol=1e-6)
    assert detail['unsupported_collapsed']
    assert torch.equal(folded[:,3],folded[:,18])
    assert len(active)==3 and torch.equal(anchor,anchor.clone())


def test_ce_matches_full_competition_and_preserves_every_unseen_column():
    g=torch.Generator().manual_seed(17)
    x=torch.randn(12,8,generator=g)
    ids=tuple(range(97));anchor=torch.nn.functional.normalize(torch.randn(8,len(ids),generator=g),dim=0)
    labels=tuple((1,5,55)[i%3] for i in range(len(x)))
    before=anchor.clone()
    w,active,report=frozen_competitor_fit(anchor,x,labels,ids,max_iter=30,block=7)
    assert active==(1,5,55) and report['unsupported_columns_preserved']==94
    absent=[i for i in ids if i not in active]
    assert torch.equal(w[:,absent],anchor[:,absent])
    assert torch.equal(anchor,before)
    indices=torch.tensor(labels)
    pre=torch.nn.functional.cross_entropy(x.double()@anchor.double(),indices,reduction='sum')
    post=torch.nn.functional.cross_entropy(x.double()@w.double(),indices,reduction='sum')
    direct_after=post+.05*(w[:,list(active)].double()-anchor[:,list(active)].double()).square().sum()
    assert abs(float(pre)-report['loss_before'])<1e-9
    assert abs(float(direct_after)-report['loss_after'])<1e-5
    assert report['loss_after']<report['loss_before']


def test_actual_competitor_rank_and_eventless_are_not_fabricated():
    scores=torch.tensor([.1,.3,.3,.2]);ids=[10,20,30,40]
    r=rank_metrics(scores,ids,30,eventful=True,eos=40)
    assert r['rank']==1 and r['worst_rank']==2 and r['margin']==0 and r['winner']==20
    assert r['winner_is_eos'] is False
    assert rank_metrics(scores,ids,30,eventful=False,eos=40)['rank'] is None
    assert rank_metrics(scores,ids,None,eventful=True,eos=40)['nll'] is None


def fake_window(t0,t1,event=False):
    return {'tick_before':t0,'tick_after':t1,'frame_ticks':list(range(t0+1,t1+1)),
            'final_zonal_event':event,'actual_ticks':t1-t0}


def fake_out(ticks,windows):
    return SimpleNamespace(zone_event_frames=[SimpleNamespace(tick_id=t) for t in ticks],
        dwell_telemetry={'recovery_windows':[dict(window=i,actual_ticks=w['actual_ticks'],
                final_zonal_event=w['final_zonal_event']) for i,w in enumerate(windows)],
            'recovery_extra_windows_used':len(windows)-1,
            'recovery_total_ticks':sum(w['actual_ticks'] for w in windows)})


def test_decoder_suffix_and_actual_recovery_frames_separate_under_stock():
    core=SimpleNamespace(life=SimpleNamespace(cfg=SimpleNamespace(language_full_window=False)))
    windows=[fake_window(10,12),fake_window(12,14,True)]
    out=fake_out([13,14],windows)
    assert verify_window_receipt(core,out,windows,10,14,1)==([13,14],[11,12,13,14])
    for broken in ([12,13,14],[13,13],[14,13],[14],[]):
        with pytest.raises(RuntimeError):verify_window_receipt(core,fake_out(broken,windows),windows,10,14,1)
    broken=[fake_window(10,12),fake_window(13,14,True)]
    with pytest.raises(RuntimeError):verify_window_receipt(core,fake_out([14],broken),broken,10,14,1)
    broken=[fake_window(10,12),dict(fake_window(12,14),frame_ticks=[13,13])]
    with pytest.raises(RuntimeError):verify_window_receipt(core,fake_out([13,13],broken),broken,10,14,1)
    with pytest.raises(RuntimeError):verify_window_receipt(core,out,windows,10,14,0)
    core.life.cfg.language_full_window=True
    assert verify_window_receipt(core,fake_out([11,12,13,14],windows),windows,10,14,1)==([11,12,13,14],[11,12,13,14])
    with pytest.raises(RuntimeError):verify_window_receipt(core,out,windows,10,14,1)


def test_window_observer_preserves_return_and_instance_method_on_exception():
    class Owner:
        def __init__(self):self.chemistry=SimpleNamespace(tick=0);self.life=Life(self)
        def _require_life(self):return self.life
        spiking_language_loop=SimpleNamespace(_final_zonal_source_mask=lambda f:torch.tensor([False]))
    class Life:
        def __init__(self,c):self.c=c
        def present(self,unused):
            self.c.chemistry.tick+=1
            return SimpleNamespace(zone_event_frames=[SimpleNamespace(tick_id=self.c.chemistry.tick,mesh_activity=torch.ones(1))])
    c=Owner()
    assert 'present' not in vars(c.life)
    with pytest.raises(RuntimeError,match='forced'):
        with observe_windows(c) as rows:
            out=c.life.present(None)
            assert out.zone_event_frames[0].tick_id==1
            assert rows[0]['frame_ticks']==[1]
            raise RuntimeError('forced')
    assert 'present' not in vars(c.life)
    assert c.life.present(None).zone_event_frames[0].tick_id==2


def test_training_receipt_rejects_holdout_reuse_or_changed_feature():
    x=torch.tensor([1.,2.,3.]); y=17
    row={'key':'a','split':'train','positions':[dict(eventful=True,target=y,feature_sha256=data_sha256(x))]}
    assert training_arrays([([x],[y],row)])[1]==(17,)
    with pytest.raises(ValueError):training_arrays([([x],[y],dict(row,split='heldout'))])
    with pytest.raises(ValueError):training_arrays([([x],[y],row),([x],[y],row)])
    with pytest.raises(ValueError):training_arrays([([x*2],[y],row)])
    with pytest.raises(ValueError):training_arrays([([x],[18],row)])


def test_native_free_call_receives_only_prompt_and_declared_policy():
    class Core:
        def pure_neural_generate_response(self,prompt,**kwargs):return prompt,kwargs
    prompt,kw=generation(Core(),'literal prompt',recovery=1,release=True,max_tokens=3)
    assert prompt=='literal prompt'
    assert kw==dict(max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,
                    mesh_recovery_extra_windows=1,release_adaptation=True)


def test_source_sphere_controls_preserve_every_fixed_weight_and_norm():
    from tools.probes.native_full_vocab_retention import project_supported_to_source_norm,sphere_competitor_fit
    g=torch.Generator().manual_seed(109)
    x=torch.randn(9,8,generator=g)
    ids=tuple(range(33));anchor=torch.nn.functional.normalize(torch.randn(8,len(ids),generator=g),dim=0)
    labels=tuple((1,7,31)[i%3] for i in range(len(x)))
    ce,active,_=frozen_competitor_fit(anchor,x,labels,ids,max_iter=30,block=5)
    projected,info=project_supported_to_source_norm(anchor,ce,active,ids)
    sphere,active,report=sphere_competitor_fit(anchor,x,labels,ids,max_iter=30,block=5)
    for candidate in (projected,sphere):
        absent=[i for i in ids if i not in active]
        assert torch.equal(candidate[:,absent],anchor[:,absent])
        torch.testing.assert_close(candidate.norm(dim=0),anchor.norm(dim=0),atol=2e-7,rtol=2e-7)
    assert report['accepted_steps']>0 and report['loss_after']<report['loss_before']
    assert info['unsupported_columns_preserved']==30 and report['unsupported_columns_preserved']==30
    assert report['max_norm_error']<2e-6


def test_frozen_competitor_unsupported_signed_zero_bytes_are_untouched():
    from tools.probes.native_full_vocab_retention import sphere_competitor_fit,project_supported_to_source_norm
    anchor=torch.tensor([[1.,0.,0.,-0.],[0.,1.,-0.,1.]],dtype=torch.float32)
    ids=(1,2,3,4)
    x=torch.tensor([[1.,0.],[0.,1.]])
    ce,active,_=frozen_competitor_fit(anchor,x,(1,2),ids,max_iter=10)
    norm,_=project_supported_to_source_norm(anchor,ce,active,ids)
    sphere,_,_=sphere_competitor_fit(anchor,x,(1,2),ids,max_iter=10)
    before=anchor[:,2:].contiguous().view(torch.uint8)
    for candidate in (ce,norm,sphere):
        assert torch.equal(candidate[:,2:].contiguous().view(torch.uint8),before)


def test_checkout_identity_is_observed_not_historical_constant(monkeypatch,tmp_path):
    import subprocess
    from tools.probes import native_full_vocab_retention as probe
    actual='1'*40
    state={'head':actual,'root':str(tmp_path),'runtime':'2'*64}
    def fake_run(args,**kwargs):
        assert args[:3]==['git','-C',str(tmp_path)]
        if args[3:]==['rev-parse','--show-toplevel']:stdout=state['root']
        elif args[3:]==['rev-parse','--verify','HEAD']:stdout=state['head']
        elif args[3:]==['status','--porcelain','--untracked-files=no']:stdout=' M tools/probe.py'
        else:raise AssertionError(args)
        return SimpleNamespace(stdout=stdout+'\n')
    monkeypatch.setattr(probe.subprocess,'run',fake_run)
    monkeypatch.setattr(probe,'runtime_source_sha256',lambda:state['runtime'])
    before=probe.source_identity(tmp_path)
    assert before['source_checkout_sha']==actual and before['reference_main']==probe.BASE
    assert before['source_checkout_sha']!=before['reference_main']
    assert before['source_checkout_tracked_dirty'] is True
    assert probe.verify_source_identity(before,probe.source_identity(tmp_path))
    state['runtime']='3'*64
    with pytest.raises(RuntimeError,match='runtime_source_sha256'):
        probe.verify_source_identity(before,probe.source_identity(tmp_path))
    state['runtime']='2'*64;state['head']='4'*40
    with pytest.raises(RuntimeError,match='source_checkout_sha'):
        probe.verify_source_identity(before,probe.source_identity(tmp_path))
    state['root']=str(tmp_path.parent)
    unrelated=probe.source_identity(tmp_path)
    assert unrelated['source_checkout_sha'] is None
    def unavailable(*a,**k):raise FileNotFoundError('git')
    monkeypatch.setattr(probe.subprocess,'run',unavailable)
    archived=probe.source_identity(tmp_path)
    assert archived['source_checkout_sha'] is None and archived['source_checkout_tracked_dirty'] is None
    assert archived['reference_main']==probe.BASE and archived['runtime_source_sha256']=='2'*64
    assert probe.verify_source_identity(archived,probe.source_identity(tmp_path))


@pytest.mark.parametrize("eos_weight,joint", [(1.,False),(2.,False),(1.,True)])
def test_sphere_only_ab_uses_original_anchor_and_one_a_conditioned_b_capture(monkeypatch,tmp_path,eos_weight,joint):
    """Orchestration contract; physical evidence remains in actual CPU receipts."""
    from contextlib import nullcontext
    import hashlib
    from tools.probes import native_full_vocab_retention as probe
    ids=(1,2,3,4,5)
    anchor=torch.eye(len(ids),dtype=torch.float32)
    loop=SimpleNamespace(token_ids=list(ids),d_features=len(ids),w_projector=anchor.clone(),
                         ensure_tokens=lambda tokens: None)
    core=SimpleNamespace(spiking_language_loop=loop,life=SimpleNamespace(),eos_token_id=5,
                         close=lambda:None)
    monkeypatch.setattr(probe,'ZiwagoPureSynapticDialogueOrganismV14',lambda **kw:core)
    monkeypatch.setattr(probe,'ExternalEvaluationBackupCache',lambda:nullcontext(SimpleNamespace(hits=0,misses=0)))
    cases=[probe.Case(f'{fam}-{split}-{target}',fam,split,'lexical','prompt',target,'color',f'{fam}-{split}',-1,-1)
           for fam,targets in (('A',(1,2)),('B',(3,4)))
           for split in ('train','heldout') for target in targets]
    monkeypatch.setattr(probe,'panel',lambda core,size:(cases,dict(zip('abcd',ids[:4]))))
    monkeypatch.setattr(probe,'digest',lambda core,omit_W=False:'nonw' if omit_W else data_sha256(loop.w_projector))
    pinned=tmp_path/'data/gpt2';pinned.mkdir(parents=True)
    assets={'vocab.json':b'placeholder vocab','merges.txt':b'placeholder merges'}
    for name,payload in assets.items():(pinned/name).write_bytes(payload)
    monkeypatch.setattr(probe,'LOCAL_ASSET_SHA',{k:hashlib.sha256(v).hexdigest() for k,v in assets.items()})
    identity={'reference_main':'base','source_checkout_sha':'head','runtime_source_sha256':'runtime','diagnostic_source_sha256':'script'}
    monkeypatch.setattr(probe,'source_identity',lambda:identity)
    captures=[];fits=[];evaluations=[]
    def capture(core,case,ids,cache,**kw):
        captures.append((case.family,case.key,data_sha256(loop.w_projector)))
        x=torch.roll(torch.eye(5)[case.target-1],1)
        z=torch.roll(torch.eye(5)[4],1)
        y=[case.target,5]
        return [x,z],y,dict(key=case.key,split=case.split,physical_ticks=3,
                           positions=[dict(eventful=True,target=t,feature_sha256=data_sha256(f)) for t,f in zip(y,(x,z))])
    def free(core,case,ids,cache,**kw):
        evaluations.append((case.family,case.split,data_sha256(loop.w_projector)))
        return dict(case_id=case.key,family=case.family,split=case.split,full_rank=[],
                    first_correct=True,exact_eos=True,eventless_decisions=0,learned_eos=True,physical_ticks=2)
    real_fit=probe.sphere_competitor_fit
    def fit(w,x,y,ids,**kw):
        assert torch.equal(w,anchor)
        out,active,detail=real_fit(w,x,y,ids,**kw)
        absent=[i for i,t in enumerate(ids) if t not in active]
        assert torch.equal(out[:,absent].contiguous().view(torch.uint8),anchor[:,absent].contiguous().view(torch.uint8))
        torch.testing.assert_close(out.norm(dim=0),anchor.norm(dim=0))
        fits.append((tuple(y),data_sha256(out),kw.get("eos_weight",1.),kw.get("joint_margin")))
        return out,active,detail
    monkeypatch.setattr(probe,'capture',capture)
    monkeypatch.setattr(probe,'free',free)
    monkeypatch.setattr(probe,'sphere_competitor_fit',fit)
    args=SimpleNamespace(seed=42,assets=tmp_path,zones=2,width=128,panel='tiny',vocabulary='pilot',
                         recovery=1,no_release=False,max_ticks=1000,max_seconds=30,max_tokens=3,
                         sphere_only=True,sphere_controls=False,fit_steps=10,ridge=.1,through='AB',
                         sphere_ab_eos_weight=eos_weight,sphere_ab_joint_margin=joint)
    receipts=[]
    result=probe.run(args,receipts.append)
    assert result['source_restored'] and torch.equal(loop.w_projector,anchor)
    if joint:
        assert [r['stage'] for r in receipts]==['start','initial_A','capture_A','fit_sphere_ce','A_sphere_ce',
            'capture_B','fit_sphere_ce','AB_baseline','fit_sphere_ce','AB_joint_margin','summary']
        assert [y for y,_,_,_ in fits]==[(1,5,2,5),(1,5,2,5,3,5,4,5),(1,5,2,5,3,5,4,5)]
        assert [m for *_,m in fits]==[None,None,.1]
        assert all('raw_train_joint_margins' in receipts[i] for i in (6,8))
    else:
        assert [r['stage'] for r in receipts]==['start','initial_A','capture_A','fit_sphere_ce','A_sphere_ce',
            'capture_B','fit_sphere_ce','B_only_sphere_ce','fit_sphere_ce','AB_sphere_ce'+('_weighted_eos' if eos_weight!=1. else ''),'summary']
        assert [y for y,_,_,_ in fits]==[(1,5,2,5),(3,5,4,5),(1,5,2,5,3,5,4,5)]
        assert [weight for _,_,weight,_ in fits]==[1.,1.,eos_weight]
    assert len(captures)==4 and all(w==data_sha256(anchor) for fam,_,w in captures if fam=='A')
    assert all(w==fits[0][1] for fam,_,w in captures if fam=='B')
    assert receipts[2]['capture_owner_W_sha']==data_sha256(anchor)
    assert receipts[5]['capture_owner_W_sha']==fits[0][1]
    assert all(r['original_anchor_W_sha']==data_sha256(anchor) for r in receipts if r['stage']=='fit_sphere_ce')
    assert len(evaluations)==24  # 4 initial A, 4 fitted A, 8 B-only, 8 AB, each includes heldout

def test_sphere_eos_weighted_objective_matches_full_native_competition():
    from tools.probes.native_full_vocab_retention import sphere_competitor_fit
    g=torch.Generator().manual_seed(101)
    anchor=torch.nn.functional.normalize(torch.randn(9,43,generator=g),dim=0)
    x=torch.randn(11,9,generator=g)
    ids=tuple(range(43));eos=42
    labels=tuple((1,2,eos)[i%3] for i in range(len(x)))
    candidate,active,report=sphere_competitor_fit(anchor,x,labels,ids,max_iter=30,eos_id=eos,eos_weight=2.)
    weights=torch.tensor([2. if t==eos else 1. for t in labels],dtype=torch.float64)
    def direct(w):
        ce=torch.nn.functional.cross_entropy(x.double()@w.double(),torch.tensor(labels),reduction='none')
        return float((weights*ce).sum()+.05*(w[:,list(active)].double()-anchor[:,list(active)].double()).square().sum())
    assert abs(report['loss_before']-direct(anchor))<1e-10
    assert abs(report['loss_after']-direct(candidate))<1e-6
    absent=[t for t in ids if t not in active]
    assert torch.equal(candidate[:,absent].contiguous().view(torch.uint8),anchor[:,absent].contiguous().view(torch.uint8))
    torch.testing.assert_close(candidate.norm(dim=0),anchor.norm(dim=0))
    assert report['train_eos_weight']==2. and report['train_eos_id']==eos
    with pytest.raises(ValueError):sphere_competitor_fit(anchor,x,labels,ids,eos_id=-1,eos_weight=2.)


def test_joint_margin_objective_and_receipt_include_strongest_frozen_non_eos():
    from tools.probes.native_full_vocab_retention import sphere_competitor_fit,raw_train_joint_margins
    g=torch.Generator().manual_seed(83)
    x=torch.randn(8,7,generator=g)
    anchor=torch.nn.functional.normalize(torch.randn(7,29,generator=g),dim=0)
    ids=tuple(range(29));eos=28
    labels=(1,eos,2,eos,1,eos,2,eos)
    candidate,active,detail=sphere_competitor_fit(anchor,x,labels,ids,max_iter=40,block=3,eos_id=eos,joint_margin=.1)
    def direct(w):
        logits=x.double()@w.double()
        ce=torch.nn.functional.cross_entropy(logits,torch.tensor(labels),reduction='sum')
        raw=torch.stack([r[eos]-r[:eos].max() if y==eos else r[y]-r[eos] for r,y in zip(logits,labels)])
        return float(ce+torch.relu(.1-raw).sum()+.05*(w[:,list(active)].double()-anchor[:,list(active)].double()).square().sum())
    assert abs(detail['loss_before']-direct(anchor))<1e-10
    assert abs(detail['loss_after']-direct(candidate))<2e-6
    absent=[t for t in ids if t not in active]
    assert torch.equal(candidate[:,absent].contiguous().view(torch.uint8),anchor[:,absent].contiguous().view(torch.uint8))
    torch.testing.assert_close(candidate.norm(dim=0),anchor.norm(dim=0))
    assert detail['joint_margin']==.1 and detail['joint_margin_coefficient']==1.
    observed=raw_train_joint_margins(candidate,x,labels,ids,eos)
    for r,feature in zip(observed['rows'],x):
        logits=feature@candidate
        if r['kind']=='STOP':
            assert r['competitor']==int(logits[:eos].argmax())
            expected=float(logits[eos].double()-logits[:eos].max().double())
        else:
            assert r['competitor']==eos
            expected=float(logits[r['target']].double()-logits[eos].double())
        assert r['margin']==expected
        assert r['satisfied']==(expected>=.1)
    with pytest.raises(ValueError):sphere_competitor_fit(anchor,x,labels,ids,eos_id=-1,joint_margin=.1)
    with pytest.raises(ValueError):sphere_competitor_fit(anchor,x,labels,ids,eos_id=eos,joint_margin=.1,eos_weight=2.)
    # Explicit STOP fixture where the largest rival is unsupported.
    w=torch.tensor([[.1,.2,.9,.4],[0.,0.,0.,0.]])
    report=raw_train_joint_margins(w,torch.tensor([[1.,0.],[1.,0.]]),(3,0),(0,1,2,3),3)
    assert report['rows'][0]['competitor']==2
    assert report['rows'][0]['margin']<0 and report['rows'][1]['margin']<0
    assert not report['all_satisfied']
