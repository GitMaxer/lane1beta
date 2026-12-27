"""Actual native greedy versus controlled prefix replay on a tiny CPU organism.

No training, protected G3, GPU, gold/inference masks, or source modification.
Prescribed prefix arms are diagnostic interventions, never free inference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from tools.probes.nightlab_round05_native_response import fixture
from ziwago.cognition.language.eos_objective import native_eos_row
from ziwago.cognition.language.trace_capture import validate_zonal_destination_support
from ziwago.organism.trainer_handoff import data_sha256

PROMPT="What sensory signals?"
COMMON_SUFFIX=(2,3,4,5)
WINDOWS=5


def _norm(x):
    return float(x.detach().double().norm())


def _metrics(ids,logits,eos,eventful,target=None):
    """Independent stable raw rank oracle; content-only ranking is diagnostic."""
    base=native_eos_row(ids,logits,eos,eventful=eventful)
    if not eventful:
        return dict(eos=base, target_rank=None, content_rank=None, target_nll=None,
                    raw_argmax=None, best_content=None, content_margin=None,
                    target_logit=None,target_vs_eos=None,order=None)
    order=sorted(range(len(ids)),key=lambda i:(-float(logits[i]),i))
    content=[i for i in order if ids[i]!=eos]
    assert base['eos_rank']==order.index(ids.index(eos))+1
    assert base['winner_token_id']==ids[order[0]]
    assert math.isclose(float(torch.softmax(logits.double(),0)[ids.index(eos)]),
                        base['eos_probability'],rel_tol=2e-6,abs_tol=1e-8)
    base['eos_logit']=float(logits[ids.index(eos)])
    if target is None:
        tr=cr=nll=margin=tl=vs_eos=None
    else:
        j=ids.index(target);tl=float(logits[j]);tr=1+order.index(j)
        cr=1+content.index(j) if j in content else None
        nll=float(-torch.log_softmax(logits.double(),0)[j])
        others=[i for i in content if i!=j]
        margin=float(logits[j]-logits[others[0]]) if others and j in content else None
        vs_eos=float(logits[j]-logits[ids.index(eos)]) if j in content else None
    return dict(eos=base,target_rank=tr,content_rank=cr,target_nll=nll,
                raw_argmax=ids[order[0]],best_content=ids[content[0]],
                content_margin=margin,target_logit=tl,target_vs_eos=vs_eos,
                order=[ids[i] for i in order])


def _row(core,prefix,pos,ids,logits,out):
    loop=core.spiking_language_loop
    assert ids==list(loop.token_ids) and len(ids)==32 and len(set(ids))==32
    assert logits.shape==(32,) and torch.isfinite(logits).all()
    frames=tuple(out.zone_event_frames)
    validate_zonal_destination_support(loop,out)
    feature=loop.last_features.detach().clone()
    read=loop.decoder_input(feature).detach().clone()
    score=logits.detach().clone()
    torch.testing.assert_close(score,(read.to(loop.w_projector)@loop.w_projector).to(score),
                               atol=0,rtol=0)
    full_frames=dict(
        ticks=[f.tick_id for f in frames],
        active=[list(f.active_zone_ids) for f in frames],
        spikes=torch.stack([f.spikes_by_zone for f in frames]).clone(),
        ff=torch.stack([f.zone_afferents for f in frames]).clone(),
        final_sources=torch.stack([f.mesh_final_source for f in frames]).clone(),
        mesh=torch.stack([f.mesh_activity for f in frames]).clone(),
        route=torch.stack([f.zone_weights for f in frames]).clone())
    eventful=bool(loop.last_spike_nonzero)
    dynamics=dict(soma=torch.stack([c.pyr.v_s for c in core.moe_cortex.columns]).clone(),
        apical=torch.stack([c.pyr.v_a for c in core.moe_cortex.columns]).clone(),
        theta=torch.stack([c.pyr.theta for c in core.moe_cortex.columns]).clone(),
        atp=core.chemistry.zone_atp.clone(),ado=core.chemistry.zone_ado.clone(),
        son_thought=core.son_column.running_thought_vec.clone())
    return dict(position=pos,prefix=list(prefix),token_ids=list(ids),eventful=eventful,
                score=score,feature=feature,read=read,frames=full_frames,
                physical_sha=data_sha256(full_frames),dynamics=dynamics,
                end_dynamics_sha=data_sha256(dynamics),
                son_state_sha=data_sha256((core.son_column.v_son,core.son_column.r_son,
                    core.son_column.running_thought_vec,core.son_column.total_son_steps)),
                son_steps=int(core.son_column.total_son_steps),
                fo_boundary_markers=int(core.life.fo.telemetry['boundary_markers']),
                raw_metrics=_metrics(ids,score,core.eos_token_id,eventful))


def _capture_free(core):
    baseline=data_sha256(core.export_runtime_state())
    cls=type(core);original_step=cls._language_token_distribution
    original_beam=cls._synthesize_neural_beam_search
    rows=[];prepared={}
    def step(owner,q_vec,prefix,pos,*args,**kwargs):
        result=original_step(owner,q_vec,prefix,pos,*args,**kwargs)
        rows.append(_row(owner,prefix,pos,*result[:3]))
        return result
    def beam(owner,q_vec,*args,**kwargs):
        assert not prepared, 'bounded greedy single beam entry'
        prepared.update(state=owner.export_runtime_state(),q=q_vec.detach().clone(),
                        tick=int(owner.chemistry.tick))
        return original_beam(owner,q_vec,*args,**kwargs)
    with core.evaluation_context():
        with patch.object(cls,'_language_token_distribution',step),patch.object(cls,'_synthesize_neural_beam_search',beam):
            result=core.pure_neural_generate_response(PROMPT,max_tokens=WINDOWS,beam_width=1,branch_factor=1)
        end_sha=data_sha256(core.export_runtime_state())
        final_tick=int(core.chemistry.tick)
    assert baseline==data_sha256(core.export_runtime_state())
    # Observer transparency positive control: unchanged generation with no
    # wrappers, exact full runtime inside evaluation as well as rolled back.
    with core.evaluation_context():
        plain=core.pure_neural_generate_response(PROMPT,max_tokens=WINDOWS,beam_width=1,branch_factor=1)
        plain_sha=data_sha256(core.export_runtime_state())
        assert plain['selected_decoder_decision_token_ids']==result['selected_decoder_decision_token_ids']
        assert plain['generation_finish_reason']==result['generation_finish_reason']
        assert plain_sha==end_sha
    assert baseline==data_sha256(core.export_runtime_state())
    selected=result['selected_decoder_decision_token_ids']
    assert [r['raw_metrics']['raw_argmax'] for r in rows if r['eventful']]==selected
    for pos,r in enumerate(rows):
        assert r['prefix']==selected[:pos]
    return prepared,rows,dict(selected=selected,finish=result['generation_finish_reason'],
        plain_observer_final_state_equal=True,end_sha=end_sha,final_tick=final_tick,
        returned_text=result['pure_weight_generated_response'])


def _commit(core,out,token,prefix):
    """Actual FO and SON calls in the native non-EOS child path (no learning)."""
    rates=core._son_firing_rates_from_output(out)
    som=core._son_prediction_errors_from_output(out).to(rates.device)
    api=torch.tensor([float(c.dendrite.last_apical_fep_error)
                      for c in core.moe_cortex.columns])
    boundary=core._mark_fo_phrase_boundary(token)
    verdict=core.son_column.observe_and_reflect_step(
        col_firing_rates=rates,col_somatic_errors=som,col_apical_errors=api,
        col_gating_weights=out.gating_weights,candidate_token_vec64=core.get_vec64(token),
        is_sentence_boundary_punct=boundary,tokens_generated_so_far=len(prefix)+1,
        syntax_transition_support=1.0 if len(prefix)+1<16 else .15,
        domain_conflict_energy=0.,learn=False)
    return dict(boundary=boundary,son_free_energy=float(verdict.son_free_energy_F))


def _replay(core,prepared,prescribed,*,commit,allow_terminal_score_override=False):
    """Actual read and physical state; supplied token only commits after event.

    Off-policy prescribed content may differ from raw winner, including EOS;
    never apply this to inference. Stop on actual event absence.
    """
    base=data_sha256(core.export_runtime_state())
    state=prepared['state']; anchor_sha=data_sha256(state)
    rows=[];prefix=[];reason='budget'
    with core.evaluation_context():
        core.load_runtime_state(state,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==anchor_sha
        for pos,target in enumerate(prescribed):
            ids,logits,out,l5=core._language_token_distribution(prepared['q'],prefix,pos)
            r=_row(core,prefix,pos,ids,logits,out)
            r['target']=target
            r['target_metrics']=_metrics(ids,r['score'],core.eos_token_id,r['eventful'],target)
            r['commit']=None
            if not r['eventful']:
                rows.append(r);reason='no_mesh_event';break
            if target is None:
                rows.append(r);reason='prescribed_reference_exhausted';break
            if r['raw_metrics']['raw_argmax']==core.eos_token_id and target!=core.eos_token_id:
                if not allow_terminal_score_override:
                    raise RuntimeError('matched native path cannot override terminal decision')
                r['raw_eos_would_stop']=True
            else:
                r['raw_eos_would_stop']=False
            if target==core.eos_token_id:
                rows.append(r);reason='prescribed_eos';break
            if commit:
                r['commit']=_commit(core,out,target,prefix)
            prefix.append(target)
            rows.append(r)
        arm_end_sha=data_sha256(core.export_runtime_state())
        final_tick=int(core.chemistry.tick)
        # Exact within nested owner and subsequent original outer restoration.
        core.load_runtime_state(state,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==anchor_sha
    assert data_sha256(core.export_runtime_state())==base
    return dict(rows=rows,committed_prefix=prefix,reason=reason,arm_end_sha=arm_end_sha,
                actual_ticks=final_tick-prepared['tick'],restored_sha=base)


def _pair(left,right):
    out=[]
    for a,b in zip(left,right):
        af,bf=a['frames'],b['frames']
        equal_ticks=af['ticks']==bf['ticks']
        def count_delta(field):
            return int((af[field]!=bf[field]).sum()) if equal_ticks else None
        fa,fb=a['feature'],b['feature']; sa,sb=a['score'],b['score']
        rows=dict(position=a['position'],left_prefix=a['prefix'],right_prefix=b['prefix'],
                  left_eventful=a['eventful'],right_eventful=b['eventful'],
                  tick_ids_equal=equal_ticks,physical_equal=a['physical_sha']==b['physical_sha'],
                  end_dynamics_equal=a['end_dynamics_sha']==b['end_dynamics_sha'],
                  end_dynamics_l2={k:_norm(a['dynamics'][k]-b['dynamics'][k]) for k in a['dynamics']},
                  son_state_equal=a['son_state_sha']==b['son_state_sha'],
                  son_step_delta=b['son_steps']-a['son_steps'],
                  fo_boundary_marker_delta=b['fo_boundary_markers']-a['fo_boundary_markers'],
                  changed_spike_cells=count_delta('spikes'),
                  changed_final_sources=count_delta('final_sources'),
                  changed_route_gates=count_delta('route'),
                  mesh_l2=_norm(af['mesh']-bf['mesh']) if equal_ticks else None,
                  afferent_l2=_norm(af['ff']-bf['ff']) if equal_ticks else None,
                  read_l2=_norm(a['read']-b['read']),feature_l2=_norm(fa-fb),
                  feature_block_l2=[_norm((fa-fb)[i:j]) for i,j in ((0,64),(64,128),(128,384),(384,512),(512,516))],
                  score_l2=_norm(sa-sb),native_scores_exact=torch.equal(sa,sb),
                  native_read_exact=torch.equal(a['read'],b['read']),
                  left_top1=a['raw_metrics']['raw_argmax'],right_top1=b['raw_metrics']['raw_argmax'])
        if a['eventful'] and b['eventful']:
            ea,eb=a['raw_metrics']['eos'],b['raw_metrics']['eos']
            rows.update(eos_rank_delta=eb['eos_rank']-ea['eos_rank'],
                        eos_margin_delta=eb['eos_margin']-ea['eos_margin'])
        else:
            rows.update(eos_rank_delta=None,eos_margin_delta=None)
        out.append(rows)
    return out


def _summary(r):
    frame=r['frames']
    return {k:v for k,v in r.items() if k not in ('score','feature','read','frames','dynamics')}|dict(
        score_sha=data_sha256(r['score']),feature_sha=data_sha256(r['feature']),
        read_sha=data_sha256(r['read']),raw_logits=r['score'].tolist(),
        tick_ids=frame['ticks'],active_zones=frame['active'],
        spike_cells=int(frame['spikes'].count_nonzero()),
        final_fresh_destinations=int((frame['final_sources']>=0).sum()))


def study(seed,capacitance):
    core=fixture(seed,capacitance=capacitance,ff_strength=2.,dwell=6)
    anchor=data_sha256(core.export_runtime_state())
    prepared,free,free_meta=_capture_free(core)
    planned=free_meta['selected'][:]
    if not free[-1]['eventful']:
        planned.append(None)
    # A None is used strictly as a sentinel for eventless native stop, not
    # a fabricated target. Native read-only ranking remains unavailable.
    matched=_replay(core,prepared,planned,commit=True)
    paired=_pair(free,matched['rows'])
    assert len(paired)==len(free)==len(matched['rows'])
    assert all(r['physical_equal'] and r['native_scores_exact'] and r['native_read_exact']
               and r['son_state_equal'] and r['fo_boundary_marker_delta']==0
               and r['end_dynamics_equal'] for r in paired)
    # Reference-only prefix replay is NOT historical teacher forcing: exact
    # same prepared state, same token IDs, but omitted FO+SON feedback.
    reference_only=_replay(core,prepared,planned,commit=False,allow_terminal_score_override=True)
    feedback=_pair(free,reference_only['rows'])
    first=free[0]['raw_metrics']
    if not free[0]['eventful']:
        raise RuntimeError('eventless fixture cannot furnish content prefix perturbation')
    contents=[t for t in first['order'] if t!=core.eos_token_id]
    # Contrast selects the best content and its strongest *other* content
    # from the real initial full vocabulary ranking, rather than a gold.
    left=contents[0];right=contents[1]
    arms={}
    for name,start in [('base_content',left),('alternate_content',right)]:
        arms[name]=_replay(core,prepared,(start,*COMMON_SUFFIX),commit=True,allow_terminal_score_override=True)
    response=_pair(arms['base_content']['rows'],arms['alternate_content']['rows'])
    punctuation=(7,2,3)
    assert core.decode_token(punctuation[0]).strip()=='.'
    p_commit=_replay(core,prepared,punctuation,commit=True,allow_terminal_score_override=True)
    p_no_commit=_replay(core,prepared,punctuation,commit=False,allow_terminal_score_override=True)
    punctuation_pair=_pair(p_commit['rows'],p_no_commit['rows'])
    if len(response)>1:
        first_distance=response[1]['score_l2']
        for r in response[1:]:
            r['score_residual_fraction_of_first_perturbation']=r['score_l2']/first_distance if first_distance>0 else None
            r['exact_recovery_at_matched_common_suffix']=bool(r['position']>=2 and r['physical_equal']
                and r['native_scores_exact'] and r['native_read_exact'] and r['end_dynamics_equal'])
    assert anchor==data_sha256(core.export_runtime_state())
    return dict(seed=seed,capacitance=capacitance,prompt=PROMPT,anchor_sha=anchor,restored_sha=data_sha256(core.export_runtime_state()),
                prepared_sha=data_sha256(prepared['state']),prepared_tick=prepared['tick'],
                free=free_meta|dict(rows=[_summary(r) for r in free]),
                matched={**matched,'rows':[_summary(r) for r in matched['rows']]},matched_comparison=paired,
                reference_only={**reference_only,'rows':[_summary(r) for r in reference_only['rows']]},
                matched_no_branch_commit_comparison=feedback,first_content_pair=[left,right],
                common_suffix=list(COMMON_SUFFIX),counterfactual={k:{**v,'rows':[_summary(r) for r in v['rows']]} for k,v in arms.items()},
                counterfactual_comparison=response,
                actual_physical_ticks=2*free_meta['final_tick']+
                    matched['actual_ticks']+reference_only['actual_ticks']+
                    sum(a['actual_ticks'] for a in arms.values())+
                    p_commit['actual_ticks']+p_no_commit['actual_ticks'],
                punctuation_reference=list(punctuation),
                punctuation_commit={**p_commit,'rows':[_summary(r) for r in p_commit['rows']]},
                punctuation_no_commit={**p_no_commit,'rows':[_summary(r) for r in p_no_commit['rows']]},
                punctuation_comparison=punctuation_pair,release_permitted=False,
                train_or_inference_policy_change=False)


def silent_control():
    core=fixture(19,capacitance=1e6,ff_strength=0.,dwell=6)
    anchor=data_sha256(core.export_runtime_state())
    prepared,rows,meta=_capture_free(core)
    assert not meta['selected'] and meta['finish']=='no_mesh_event'
    replay=_replay(core,prepared,[None],commit=True)
    pair=_pair(rows,replay['rows'])
    assert len(pair)==1 and pair[0]['physical_equal'] and pair[0]['native_scores_exact']
    assert len(rows)==1 and not rows[0]['eventful']
    assert data_sha256(core.export_runtime_state())==anchor
    return dict(anchor_sha=anchor,restored_sha=data_sha256(core.export_runtime_state()),
                prepared_tick=prepared['tick'],free=meta|dict(rows=[_summary(r) for r in rows]),
                matched_comparison=pair,matched_ticks=replay['actual_ticks'],
                actual_physical_ticks=2*meta['final_tick']+replay['actual_ticks'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=dict(experiment='actual native greedy and controlled same-owner prefix response',
                studies=[study(19,.1),study(73,1.),study(4,.1)],
                natural_eos_fixture_selection='first EOS in untrained seeds 0 through 4; bootstrapped control, not prevalence estimate',
                silent_control=silent_control())
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
