"""Native free-generation receipt validation, tiny CPU not language claims."""
import copy
import math
import pytest
import torch

from test_trace_first_trainer import tiny
from ziwago.evaluation.native_generation_probe import (
    GenerationCase, run_native_generation_probe, score_raw_generation,
)
from ziwago.organism.trainer_handoff import data_sha256


def configure(c,eventful):
    cfg=copy.deepcopy(c.life.cfg)
    cfg.language_full_window=True;cfg.ticks_per_token=3 if eventful else 2
    c.enable_integrated_organism(cfg)
    for col in c.moe_cortex.columns:
        col.pyr.cfg.stochastic=False
        col.pyr.theta.fill_(-80. if eventful else 250.)
        col.pyr.theta_base.fill_(-80. if eventful else 250.)
    return c


def sha(c):
    return data_sha256(c.export_runtime_state())


CASE=GenerationCase('c','family','What neurons',('Answer',))


def test_real_silent_output_and_repeated_observer_rollback(tiny):
    c=configure(tiny,False)
    before=sha(c)
    reports=[]
    for _ in range(2):
        report=run_native_generation_probe(c,[CASE],max_tokens=3)
        row=report['rows'][0]
        assert report['observed_rollout_receipts_verified']
        assert row['native_surface_verified']
        assert row['observed_output']=='' and row['surface_ids']==[]
        assert row['eventless_decisions']==1 and not row['content_exact']
        assert row['finish_reason']=='no_mesh_event'
        assert row['observed_distribution_ticks']==2
        assert row['observed_prefill_ticks']==2
        assert row['physical_ticks']==4
        assert row['observed_post_distribution_ticks']==row['observed_between_distribution_ticks']==0
        assert sha(c)==before and '_language_token_distribution' not in vars(c)
        reports.append(row)
    assert reports[0]==reports[1]


def test_real_eventful_multi_step_and_raw_rank(tiny):
    c=configure(tiny,True)
    before=sha(c)
    row=run_native_generation_probe(c,[CASE],max_tokens=3)['rows'][0]
    assert row['finish_reason']=='token_budget'
    assert len(row['decision_ids'])==len(row['surface_ids'])==3
    assert row['eventless_decisions']==0 and row['native_surface_verified']
    assert row['observed_output']==c.decode_tokens(row['surface_ids']).strip()
    assert row['observed_distribution_ticks']==9
    assert row['physical_ticks']==row['observed_distribution_ticks']+row['observed_prefill_ticks']
    for i,rec in enumerate(row['raw_decisions']):
        assert rec['position']==i
        assert rec['argmax']==rec['selected']==row['decision_ids'][i]
        assert 1<=rec['raw_eos']['eos_rank']<=32
        assert 0<=rec['raw_eos']['eos_probability']<=1
    assert sha(c)==before


def test_actual_empty_native_result_forged_text_cannot_get_credit(tiny,monkeypatch):
    c=configure(tiny,False)
    original=c.pure_neural_generate_response
    witnessed=[]
    def altered(*a,**kw):
        raw=original(*a,**kw)
        assert raw['pure_weight_generated_response']=='' and raw['selected_surface_token_ids']==[]
        raw['pure_weight_generated_response']='Answer'
        legacy=score_raw_generation(CASE,raw,eos_token_id=c.eos_token_id,
                                    physical_ticks=c.chemistry.tick,max_tokens=3,expected_vocab_count=32)
        assert legacy['content_exact'] and not legacy['native_surface_verified']
        witnessed.append(True)
        return raw
    monkeypatch.setattr(c,'pure_neural_generate_response',altered)
    before=sha(c)
    with pytest.raises(ValueError,match='response text differs'):
        run_native_generation_probe(c,[CASE],max_tokens=3)
    assert witnessed==[True]
    assert sha(c)==before and '_language_token_distribution' not in vars(c)


@pytest.mark.parametrize('bad',['position','prefix','frame_tick','rank','probability','status','decision_branch','extra_decision','terminal','fabricated_event','policy'])
def test_tampered_actual_eventful_result_refused_and_state_restored(tiny,monkeypatch,bad):
    c=configure(tiny,True)
    original=c.pure_neural_generate_response
    executed=[]
    def altered(*a,**kw):
        r=original(*a,**kw)
        assert len(r['token_evidence_trace'])==3
        t=r['token_evidence_trace'][0]
        if bad=='position':t['position']=False
        if bad=='prefix':t['prefix']=[1]
        if bad=='frame_tick':t['mesh_event_frames'][0]['tick_id']+=1
        if bad=='rank':t['raw_eos']['eos_rank']=0
        if bad=='probability':t['raw_eos']['eos_probability']=float('nan')
        if bad=='status':t['decision_status']='non_finite_logits'
        if bad=='decision_branch':t['decision']['branch_token_ids']=[]
        if bad=='extra_decision':r['token_evidence_trace'].append(copy.deepcopy(t))
        if bad=='terminal':r['generation_finish_reason']='invented'
        if bad=='fabricated_event':t['mesh_event_available']=False
        if bad=='policy':r['cortical_fast_adaptation_release']['applied']=True
        executed.append(True)
        return r
    monkeypatch.setattr(c,'pure_neural_generate_response',altered)
    before=sha(c)
    with pytest.raises(ValueError):
        run_native_generation_probe(c,[CASE],max_tokens=3)
    assert executed==[True] and sha(c)==before
    assert '_language_token_distribution' not in vars(c)


def test_native_invalid_distribution_is_not_eventless_evidence(tiny,monkeypatch):
    c=configure(tiny,False)
    original=c._language_token_distribution
    executed=[]
    def invalid(*a,**kw):
        tokens,logits,out,l5=original(*a,**kw)
        assert len(tokens)==32
        row=c.last_token_evidence_trace[-1]
        row.update(decision_status='non_finite_logits',mesh_event_available=False,
                   candidate_count=0,argmax_token_id=None)
        executed.append(True)
        return [],torch.empty(0,dtype=logits.dtype),out,l5
    monkeypatch.setattr(c,'_language_token_distribution',invalid)
    before=sha(c)
    for _ in range(2):
        with pytest.raises(ValueError,match='distribution failure'):
            run_native_generation_probe(c,[CASE],max_tokens=3)
        assert vars(c)['_language_token_distribution'] is invalid
        assert sha(c)==before
    assert executed==[True,True]


def test_exception_after_real_native_generation_removes_observer(tiny,monkeypatch):
    c=configure(tiny,True)
    original=c.pure_neural_generate_response
    executed=[]
    def failure(*a,**kw):
        r=original(*a,**kw)
        assert r['selected_decoder_decision_token_ids']
        executed.append(True)
        raise RuntimeError('late diagnostic failure')
    monkeypatch.setattr(c,'pure_neural_generate_response',failure)
    before=sha(c)
    with pytest.raises(RuntimeError,match='late diagnostic failure'):
        run_native_generation_probe(c,[CASE],max_tokens=3)
    assert executed==[True] and sha(c)==before
    assert '_language_token_distribution' not in vars(c)


def test_real_immediate_eos_distinguished_from_silence(tiny):
    c=configure(tiny,True)
    before=sha(c)
    # Controlled decoder preparation: read one genuine native feature from a
    # rolled-back exploratory call, then set the fixture's EOS column to its
    # direction and all competing columns to the opposite. No logits or
    # token decisions are replaced during the actual probe.
    with c.evaluation_context():
        raw=c.pure_neural_generate_response(CASE.prompt,max_tokens=1,use_ngrams=False,
                beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
        assert raw['selected_decoder_decision_token_ids']
        v=c.spiking_language_loop.decoder_input(c.spiking_language_loop.last_features).clone()
    assert sha(c)==before and float(v.norm())>0.
    with torch.no_grad():
        v=v/v.norm()
        w=c.spiking_language_loop.w_projector
        w.copy_(-v[:,None].expand_as(w))
        w[:,c.spiking_language_loop.token_to_col[c.eos_token_id]].copy_(v)
    before=sha(c)
    row=run_native_generation_probe(c,[CASE],max_tokens=3)['rows'][0]
    assert row['finish_reason']=='learned_eos' and row['immediate_eos']
    assert row['decision_ids']==[c.eos_token_id] and not row['surface_ids']
    assert row['eventless_decisions']==0 and row['empty']
    assert row['raw_decisions'][0]['raw_eos']['eos_rank']==1
    assert row['raw_decisions'][0]['raw_eos']['winner_token_id']==c.eos_token_id
    assert sha(c)==before


def test_native_positional_budget_not_requested_budget(tiny):
    c=configure(tiny,True)
    c.dendritic_plateau_readout.max_pos=1
    before=sha(c)
    row=run_native_generation_probe(c,[CASE],max_tokens=3)['rows'][0]
    assert row['finish_reason']=='token_budget' and len(row['decision_ids'])==1
    assert sha(c)==before


def test_target_blind_receipt_and_physical_budget_rollback(tiny):
    c=configure(tiny,True)
    before=sha(c)
    r=run_native_generation_probe(c,[CASE],max_tokens=1)['rows'][0]
    accepted=GenerationCase(CASE.case_id,CASE.family_id,CASE.prompt,(r['observed_output'],))
    paired=run_native_generation_probe(c,[accepted],max_tokens=1)['rows'][0]
    assert not r['content_exact'] and paired['content_exact']
    assert {k:v for k,v in r.items() if k!='content_exact'}=={k:v for k,v in paired.items() if k!='content_exact'}
    assert sha(c)==before
    with pytest.raises(TimeoutError,match='No partial'):
        run_native_generation_probe(c,[CASE],max_tokens=1,max_physical_ticks=1)
    assert sha(c)==before and '_language_token_distribution' not in vars(c)
