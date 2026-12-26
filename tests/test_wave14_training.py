from dataclasses import replace
import pytest
import torch
from test_trace_first_trainer import tiny, _corpus, _sdr
from ziwago.cortex import trace_first_trainer as tr
from ziwago.cortex.full_flat_trainer import balanced_zone_mse
from ziwago.cognition.language.eos_objective import CONTINUE,STOP,UNKNOWN
from ziwago.cognition.language.representation_ceiling import paired_margin_ceiling
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle


def test_margin_necessary_not_sufficient():
    a=torch.tensor([[1.,0.],[1.,0.]])
    b=torch.tensor([[1.,0.],[0.,1.]])
    y=torch.tensor([0,0]);z=torch.tensor([1,1])
    r=paired_margin_ceiling(a,b,torch.eye(2),y,z)
    assert r['exact_feature_collisions']==r['below_required_margin_bound']==1
    assert r['rows'][0]['margin_upper_bound']==0
    assert r['rows'][1]['margin_upper_bound']==pytest.approx(2**.5)
    assert not r['sufficiency_claimed']
    with pytest.raises(ValueError):paired_margin_ceiling(a,b,torch.eye(2)*2,y,z)
    g=torch.Generator().manual_seed(7)
    a=torch.rand(50,5,generator=g);b=torch.rand(50,5,generator=g)
    w=torch.nn.functional.normalize(torch.rand(5,3,generator=g),dim=0)
    r=paired_margin_ceiling(a,b,w,torch.zeros(50,dtype=torch.long),torch.ones(50,dtype=torch.long))
    assert all(min(i['margin_a'],i['margin_b'])<=i['margin_upper_bound']+1e-6 for i in r['rows'])


def test_dormant_not_supervised_silence():
    rates=torch.zeros(2,3,2);rates[0,0]=1
    predicted=torch.ones_like(rates,requires_grad=True)
    mask=torch.tensor([[True,False,False],[True,True,False]])
    loss=balanced_zone_mse(predicted,rates,exposed=mask)
    assert loss.item()==pytest.approx(.75)
    loss.backward()
    assert predicted.grad[:,2].count_nonzero()==0
    assert predicted.grad[0,1].count_nonzero()==0
    assert predicted.grad[1,1].count_nonzero()>0
    with pytest.raises(ValueError):balanced_zone_mse(predicted,rates,exposed=~mask)


@pytest.mark.parametrize('annotated',[False,True])
def test_eos_labels_and_trim_preserve_scored_prefix(tiny,annotated):
    corpus=_corpus(); cfg=tr.TraceFitConfig(annotated_input=annotated,context_tokens=64,sequence_length=4,batch_size=2)
    a=list(tr.TraceBatchStream(corpus,'train',cfg,_sdr).iter())
    b=list(tr.TraceBatchStream(corpus,'train',replace(cfg,eos_diagnostics=True,trim_trailing_pad=True),_sdr).iter())
    assert len(a)==len(b) and all(len(x)==8 for x in a)
    assert any(bb[0].shape[1]<aa[0].shape[1] for aa,bb in zip(a,b))
    eos=0
    for aa,bb in zip(a,b):
        for x,y in zip(aa,bb[:8]):
            if x is None:assert y is None;continue
            assert torch.equal(x[:,:y.shape[1]],y)
        cls=bb[8];assert not cls[~bb[3]].any()
        assert not (cls.eq(STOP)&bb[1].ne(tiny.eos_token_id)).any()
        assert not (cls.eq(CONTINUE)&bb[1].eq(tiny.eos_token_id)).any()
        eos+=int((cls==STOP).sum())
    assert eos>0


def test_f1_independent_dynamics_fit_and_native_eos(tiny,tmp_path):
    corpus=_corpus();path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    cfg=tr.TraceFitConfig(scope='dynamics_only',max_positions=16,max_dev_positions=12,
        groups=16,sequence_length=4,context_tokens=64,batch_size=4,chunk=16,
        strict_exposure=True,trim_trailing_pad=True,eos_diagnostics=True,
        eos_continue_weight=.1,eos_stop_weight=.05,max_seconds=60)
    rates=torch.zeros(2,2,128);rates[:,0,0]=1
    cal={'runtime_sha256':anchor['anchor']['runtime_sha256'],'corpus_records_sha256':corpus.manifest['records_sha256'],
         'traces':[{'record_key':corpus.shard('train')[0].key,'afferents':torch.ones(2,64),
                    'native_read':torch.zeros(2,516),'native_rates':rates,'exposed':torch.ones(2,2,dtype=torch.bool)}]}
    original,candidate,r=tr.fit_trace_first(tiny,corpus,anchor_path=path,anchor_receipt=anchor,config=cfg,calibration=cal)
    assert r['status']=='NOT_ACCEPTED' and r['decoder_frozen_during_fit']
    assert 'decoder_sll' not in r['changed_slots'] and r['changed_slots']
    assert torch.equal(candidate['packages']['decoder_sll']['payload']['w_projector'],original['weights']['decoder_sll']['w_projector'])
    assert r['calibration_exposed_steps_per_zone']==[2,2] and r['calibration_active_steps_per_zone']==[2,0]
    assert all(r['calibration_used_exposure_steps_per_zone']) and r['calibration_alignment_updates']>0
    assert r['eos_training']['continue_eventful_update_positions']>0 and r['eos_training']['stop_eventful_update_positions']>0
    assert r['before']['eos']['continue']['total']+r['before']['eos']['stop']['total']+r['before']['eos']['unknown_total']==r['before']['positions']
    assert export_native_bundle(tiny)['export_sha256']==original['export_sha256']
    cal['traces'][0]['exposed'][:,1]=False
    with pytest.raises(ValueError,match='every zone'):
        tr._calibration(cal,original,corpus,torch.device('cpu'),cfg)


def test_native_capture_prompt_leakage_different_answers():
    from ziwago.organism.native_replay_capture import capture_native_replay_split,NativeReplayCase
    t=NativeReplayCase('train','A','Same prompt','A')
    d=NativeReplayCase('dev','B',' SAME  prompt ','B')
    with pytest.raises(ValueError,match='leakage'):
        capture_native_replay_split(None,[t],[d],anchor_path=None,anchor_receipt=None)


def test_real_raw_generation_probe(tiny):
    import copy
    from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    before=export_native_bundle(tiny)['export_sha256']
    r=run_native_generation_probe(tiny,[GenerationCase('a','A','What neurons',('neurons',))],
                                  max_tokens=3,max_seconds=60.)
    assert r['case_count']==1 and r['physical_ticks']>0 and not r['release_permitted']
    assert export_native_bundle(tiny)['export_sha256']==before
    assert len(r['rows'][0]['decision_ids'])<=3


def test_raw_generation_scores_content_and_eos_separately():
    from ziwago.evaluation.native_generation_probe import GenerationCase,score_raw_generation
    c=GenerationCase('c','f','Question',('Answer',))
    def row(t):
        return {'mesh_event_available':True,'position':0,'candidate_count':32,'learned_vocabulary_count':32,
                'argmax_token_id':t,'decision':{'committed':True,'selected_token_id':t},
                'raw_eos':{'available':True,'winner_token_id':t,'eos_probability':.0001}}
    r={'generation_route':'beam_decoder','main_beam_entered':True,'online_dopamine_imprinted_tokens':0,
       'anti_repeat_heuristics_enabled':False,'legacy_ngram_request':{'active':False},
       'pure_weight_generated_response':'Answer','selected_surface_token_ids':[2],
       'selected_decoder_decision_token_ids':[2],'token_evidence_trace':[row(2)],
       'generation_finish_reason':'max_tokens','generated_tokens_count':1}
    def score():return score_raw_generation(c,r,eos_token_id=31,physical_ticks=4,max_tokens=4)
    assert score()['content_exact'] and not score()['completed_correct']
    r['generation_finish_reason']='learned_eos';r['selected_decoder_decision_token_ids']=[2,31];r['token_evidence_trace'].append(row(31))
    assert score()['completed_correct']
    r['pure_weight_generated_response']='';r['selected_surface_token_ids']=[];r['selected_decoder_decision_token_ids']=[31];r['token_evidence_trace']=[row(31)];r['generated_tokens_count']=0
    assert score()['immediate_eos'] and not score()['completed_correct']
    r['token_evidence_trace'][0]['decision']['selected_token_id']=2
    with pytest.raises(ValueError):score()


@pytest.mark.parametrize('annotated',[False,True])
def test_trim_matches_full_f1_objective_and_gradients(tiny,annotated):
    import copy
    from ziwago.cortex.grouped_external_cortex import GroupedExternalCortex
    from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout
    from ziwago.cognition.language.trace_dual_ce import mixed_role_geometry_loss
    from ziwago.cognition.language.eos_objective import eos_rank_margin
    cfg=tr.TraceFitConfig(annotated_input=annotated,context_tokens=32,sequence_length=4,batch_size=3,eos_diagnostics=True)
    corpus=_corpus(); full=next(tr.TraceBatchStream(corpus,'train',cfg,_sdr).iter())
    cut=next(tr.TraceBatchStream(corpus,'train',replace(cfg,trim_trailing_pad=True),_sdr).iter())
    assert cut[0].shape[1]<full[0].shape[1]
    model=GroupedExternalCortex.from_cortex(tiny.moe_cortex,groups=16,recurrent_backend='composed')
    head=ReducedMeshReadout(tiny.moe_cortex.synaptic_mesh,tiny.spiking_language_loop,groups=16)
    table=tr._table(tiny,'cpu')
    def one(batch):
        m0,h=copy.deepcopy(model),copy.deepcopy(head)
        read,events,y,mask,foil,fm,_=tr._read(m0,h,table,batch,'cpu')
        loss=mixed_role_geometry_loss(read,h.projector,y,valid=mask,eventful=events,scale=8.,raw_weight=.25,foils=foil,foil_mask=fm,chunk=16)
        loss=loss+eos_rank_margin(read[mask],h.projector,y[mask],batch[8][mask],events[mask],eos_column=tiny.eos_token_id,chunk=16)
        loss.backward()
        return loss.detach(),read[mask].detach(),events[mask],{k:p.grad for k,p in list(m0.named_parameters())+[(f'head.{n}',p) for n,p in h.named_parameters()]}
    x,y=one(full),one(cut)
    torch.testing.assert_close(x[0],y[0],rtol=2e-6,atol=2e-7)
    torch.testing.assert_close(x[1],y[1],rtol=2e-6,atol=2e-7)
    assert torch.equal(x[2],y[2])
    for k,g in x[3].items():
        if g is None:assert y[3][k] is None
        else:torch.testing.assert_close(g,y[3][k],rtol=2e-5,atol=2e-7)


def test_native_pair_diagnostic_exact_capture(tiny,tmp_path):
    import copy
    from ziwago.organism.native_replay_capture import capture_native_replay_cases,NativeReplayCase
    from ziwago.cognition.language.representation_ceiling import diagnose_native_replay_pairs
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    p=tmp_path/'native.pt';anchor=save_trace_anchor(tiny,p)
    a=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    b=NativeReplayCase('b','scene','Which signal','sensory',('sensory',))
    assert tiny.encode_text(a.response)!=tiny.encode_text(b.response)
    batch,receipt=capture_native_replay_cases(tiny,[a,b],anchor_path=p,anchor_receipt=anchor,
                  disposable=True,max_positions=8,max_seconds=60.)
    r=diagnose_native_replay_pairs(tiny,batch,[a,b],receipt,[('a:0','b:0')],anchor_path=p,anchor_receipt=anchor)
    assert r['requested_pairs']==1 and not r['release_permitted']
    assert len(r['eventless_pairs'])+(0 if r['geometry'] is None else r['geometry']['pairs'])==1
    assert export_native_bundle(tiny)['original']==anchor['anchor']
    with pytest.raises(ValueError,match='identity'):
        diagnose_native_replay_pairs(tiny,batch,[b,a],receipt,[('a:0','b:0')],anchor_path=p,anchor_receipt=anchor)


def test_training_inventory_is_actual_supported_owners_only(tiny):
    from ziwago.organism.module_training_inventory import describe_training_inventory
    before=export_native_bundle(tiny)
    r=describe_training_inventory(tiny)
    assert r['slot_count']==4
    assert {s['slot_id'] for s in r['slots']}==set(before['weights'])
    assert r['dense_elements']==sum(t.numel() for w in before['weights'].values() for t in w.values())
    assert 0<r['eligible_elements_upper_bound']<=r['dense_elements']
    assert any(s['area']=='memory_ca3_lexical' for s in r['missing_or_frozen_adapters'])
    assert not r['whole_organism_count_claimed'] and not r['release_permitted']
    assert export_native_bundle(tiny)['export_sha256']==before['export_sha256']


def test_real_zone_capture_has_actual_exposure_and_clock(tiny,tmp_path):
    import copy
    from ziwago.organism.native_replay_capture import capture_native_replay_cases,NativeReplayCase
    from ziwago.organism.trainer_handoff import data_sha256
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    p=tmp_path/'zones.pt';anchor=save_trace_anchor(tiny,p)
    c=NativeReplayCase('a','scene','Which neuron','neurons',('neurons',))
    batch,r=capture_native_replay_cases(tiny,[c],anchor_path=p,anchor_receipt=anchor,
                       capture_zones=True,disposable=True,max_positions=8,max_seconds=60.)
    assert r['capture_protocol']=={
        'id': 'native_teacher_forced_likelihood.v1',
        'release_fast_adaptation': False,
        'prefix_commit_protocol': 'reference_prefix_no_production_branch_commit',
        'fo_phrase_boundary_feedback': False,
        'son_reset_and_observe': False,
        'production_route_parity_verified': False,
    }
    zone=r['zone_capture'];assert zone['sha256']==data_sha256(zone['evidence'])
    assert len(zone['evidence'])==r['positions'] and not zone['prefill_included']
    for i,rec in enumerate(zone['evidence']):
        assert [x['tick_id'] for x in rec['frames']]==batch.tick_ids[i][batch.tick_ids[i]>=0].tolist()
        for x in rec['frames']:
            assert not x['spikes'][~x['exposed']].any() and not x['zone_afferents'][~x['exposed']].any()
    assert zone['zone_cells']==sum(f['spikes'].numel() for rec in zone['evidence'] for f in rec['frames'])
    assert export_native_bundle(tiny)['original']==anchor['anchor']
    with pytest.raises(ValueError,match='budget'):
        capture_native_replay_cases(tiny,[c],anchor_path=p,anchor_receipt=anchor,capture_zones=True,max_zone_cells=1,disposable=True)
    assert export_native_bundle(tiny)['original']==anchor['anchor']


def test_tokenized_prompt_leakage_before_anchor(tiny):
    from ziwago.organism.native_replay_capture import capture_native_replay_split,NativeReplayCase
    t=NativeReplayCase('train','A','First','A');d=NativeReplayCase('dev','B','Second','B')
    old=tiny.encode_text;tiny.encode_text=lambda _: [7]
    try:
        with pytest.raises(ValueError,match='tokenized prompt leakage'):
            capture_native_replay_split(tiny,[t],[d],anchor_path=None,anchor_receipt=None)
    finally:tiny.encode_text=old


def test_real_zone_calibration_bridge_is_train_only(tiny,tmp_path):
    import copy
    from ziwago.organism.native_replay_capture import capture_native_replay_cases,NativeReplayCase
    from ziwago.organism.native_zone_calibration import compile_native_zone_calibration
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    corpus=_corpus();r=corpus.shard('train')[0]
    c=NativeReplayCase(r.key,r.component_id,r.raw.prompt,r.response)
    p=tmp_path/'native.pt';anchor=save_trace_anchor(tiny,p)
    batch,receipt=capture_native_replay_cases(tiny,[c],anchor_path=p,anchor_receipt=anchor,
                        capture_zones=True,disposable=True,max_positions=16,max_seconds=60.)
    cal=compile_native_zone_calibration(tiny,batch,[c],receipt,corpus)
    assert cal['traces'][0]['native_rates'].shape==(r.scored_positions,2,128)
    assert not cal['native_tick_parity_claimed']
    assert cal['physical_capture_sha256']==receipt['zone_capture']['sha256']
    original=export_native_bundle(tiny)
    traces,counts,exposure=tr._calibration(cal,original,corpus,torch.device('cpu'),tr.TraceFitConfig(strict_exposure=True))
    assert all(exposure) and len(traces)==1 and all(a<=b for a,b in zip(counts,exposure))
    cal['traces'][0]['native_rates'].zero_()
    with pytest.raises(ValueError,match='digest'):
        tr._calibration(cal,original,corpus,torch.device('cpu'),tr.TraceFitConfig(strict_exposure=True))


def test_real_generation_ablation_restores_all_arms(tiny):
    import copy
    from dataclasses import asdict
    from ziwago.organism.native_slot_bundle import make_native_bundle
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.evaluation.native_generation_probe import GenerationCase,run_generation_ablation
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    source=export_native_bundle(tiny)
    bundle=make_native_bundle(source,source['weights'],learning_rule_id='fixture_noop',live_refinement_mode='chemistry_gain_only')
    cases=[GenerationCase('a','scene','Which neuron',('neurons',))]
    report=run_generation_ablation(tiny,source,bundle,cases,
                      expected_cases_sha256=data_sha256([asdict(c) for c in cases]),
                      disposable=True,max_tokens=2,max_seconds=60.)
    assert report['original_restored'] and not report['release_permitted']
    rows=[a['probe']['rows'][0] for a in report['arms'].values()]
    assert len(rows)==4 and all(r['decision_ids']==rows[0]['decision_ids'] for r in rows)
    assert export_native_bundle(tiny)['export_sha256']==source['export_sha256']
