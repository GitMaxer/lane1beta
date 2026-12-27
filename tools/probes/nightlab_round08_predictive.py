"""Offline 2x2 native FO/SON branch-commit causal response (tiny CPU only).

Actual native physics and distribution; no learned weight changes, masks,
architecture changes, production actions, or G3. Prescribed token histories
are deliberately off-policy observation arms from one actual prepared owner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from tools.probes.nightlab_round05_native_response import fixture
from tools.probes.nightlab_round07_prefix_response import (
    _capture_free,_metrics,_norm,_pair,_replay,_row,_summary,
)
from ziwago.organism.trainer_handoff import data_sha256

PRESCRIBED=(7,2,3,4)
ARMS={'00':(False,False),'10':(True,False),'01':(False,True),'11':(True,True)}


def _fo_expected(relay,x,ach,ne,boundary):
    """Independent FP64 FO receipt oracle for the unmodified native step."""
    x=x.detach().double()
    active=x.abs().sum(0)>1e-3
    previous=relay.silence_ms.detach().double()
    silence=torch.where(active,torch.zeros_like(previous),previous+1)
    wake=active & (previous>50.)
    vigilance=ach+ne
    h_inf=(silence/50+max(0.,.6-vigilance)+(.8 if boundary else 0.)).clamp(0,1)
    h=.88*relay.h_t.detach().double()+.12*h_inf
    burst=vigilance<.5 or bool(silence.mean()>50.) or boundary or bool(wake.any())
    if burst:
        gain=torch.where(wake,torch.full_like(h,3.),1+1.2*h)
        y=torch.tanh(x*2)*gain
        h=torch.where(active,h*.25,h)
    else:
        y=x
    # Gate values are already owned by native TRN.
    g=relay.gate.detach().double()
    return y*g.unsqueeze(0),h,'burst' if burst else 'tonic'


def _post_commit_snapshot(core):
    son=core.son_column; fo=core.life.fo
    return dict(fo_pending=bool(fo._boundary_pending),
        fo_count=int(fo.telemetry['boundary_markers']),
        son_steps=int(son.total_son_steps),son_free_energy=float(son.prev_free_energy),
        son_epistemic=float(son.epistemic_drive),
        son_thought=son.running_thought_vec.detach().clone(),
        son_v=son.v_son.detach().clone(),son_r=son.r_son.detach().clone())


def _commit(core,out,token,prefix,*,fo,son):
    """Isolate two *existing* calls while preserving truthful punctuation."""
    # The production code derives these from the current real distribution.
    # Both are pure observations; no mock spikes, SON or output logits.
    rates=core._son_firing_rates_from_output(out)
    som=core._son_prediction_errors_from_output(out).to(rates.device)
    api=torch.tensor([float(c.dendrite.last_apical_fep_error)
                      for c in core.moe_cortex.columns])
    punct=core.decode_token(token).strip().lower().endswith(('.', '!', '?'))
    if fo:
        assert core._mark_fo_phrase_boundary(token)==punct
    verdict=None
    if son:
        v=core.son_column.observe_and_reflect_step(
            col_firing_rates=rates,col_somatic_errors=som,col_apical_errors=api,
            col_gating_weights=out.gating_weights,candidate_token_vec64=core.get_vec64(token),
            is_sentence_boundary_punct=punct,tokens_generated_so_far=len(prefix)+1,
            syntax_transition_support=1.0 if len(prefix)+1<16 else .15,
            domain_conflict_energy=0.,learn=False)
        verdict=dict(free_energy=float(v.son_free_energy_F),confidence=float(v.son_confidence),
                     motor_stop=bool(v.son_motor_stop_triggered),
                     optimal_readout_temperature=float(v.optimal_readout_temperature),
                     trn_column_gain_modulation=v.trn_column_gain_modulation.detach().clone())
    return dict(punctuation=punct,fo_call=fo,son_call=son,verdict=verdict,
                post=_post_commit_snapshot(core))


def _arm(core,prepared,*,fo,son):
    base=data_sha256(core.export_runtime_state())
    state=prepared['state']; anchor_sha=data_sha256(state)
    rows=[];prefix=[];reason='budget'
    relay_class=type(core.life.fo);real_step=relay_class.step
    # Return genuine FO output untouched, record direct physical relay.
    receipts=[]
    def observed_step(relay,x,ach,ne,boundary_burst=False):
        assert relay is core.life.fo
        pending=bool(relay._boundary_pending or boundary_burst)
        expected,h,mode=_fo_expected(relay,x,ach,ne,pending)
        marker_before=int(relay.telemetry['boundary_markers'])
        y=real_step(relay,x,ach,ne,boundary_burst=boundary_burst)
        torch.testing.assert_close(y.double(),expected,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(relay.h_t.double(),h,atol=2e-6,rtol=2e-6)
        assert relay.mode==mode and not relay._boundary_pending
        marker=int(relay.telemetry['boundary_markers'])
        assert marker-marker_before==int(pending)
        receipts.append(dict(tick=int(core.chemistry.tick),boundary=pending,mode=mode,
            marker_count=marker,input=x.detach().clone(),output=y.detach().clone(),
            h_t=relay.h_t.detach().clone(),oracle_error=_norm(y-expected),
            oracle_h_error=_norm(relay.h_t-h)))
        return y
    with core.evaluation_context():
        core.load_runtime_state(state,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==anchor_sha
        anchor_son_steps=int(core.son_column.total_son_steps)
        anchor_markers=int(core.life.fo.telemetry['boundary_markers'])
        for pos,target in enumerate(PRESCRIBED):
            receipts.clear()
            with patch.object(relay_class,'step',observed_step):
                ids,logits,out,l5=core._language_token_distribution(prepared['q'],prefix,pos)
            r=_row(core,prefix,pos,ids,logits,out)
            r['target']=target
            r['target_metrics']=_metrics(ids,r['score'],core.eos_token_id,r['eventful'],target)
            r['raw_eos_would_stop']=bool(r['raw_metrics']['raw_argmax']==core.eos_token_id)
            r['fo_receipts']=list(receipts)
            assert [x['tick'] for x in receipts]==r['frames']['ticks']
            r['fo_input']=torch.stack([x['input'] for x in receipts])
            r['fo_output']=torch.stack([x['output'] for x in receipts])
            r['fo_h_t']=torch.stack([x['h_t'] for x in receipts])
            r['commit']=None
            if not r['eventful']:
                rows.append(r);reason='no_mesh_event';break
            r['commit']=_commit(core,out,target,prefix,fo=fo,son=son)
            prefix.append(target)
            rows.append(r)
        final_tick=int(core.chemistry.tick)
        end_sha=data_sha256(core.export_runtime_state())
        final_son_steps=int(core.son_column.total_son_steps)-anchor_son_steps
        final_markers=int(core.life.fo.telemetry['boundary_markers'])-anchor_markers
        core.load_runtime_state(state,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==anchor_sha
    assert data_sha256(core.export_runtime_state())==base
    return dict(rows=rows,committed_prefix=prefix,reason=reason,
        actual_ticks=final_tick-prepared['tick'],end_sha=end_sha,restored_sha=base,
        final_son_steps=final_son_steps,final_markers=final_markers)


def _contrast(v00,v10,v01,v11):
    """Difference-of-differences, paired at same native prefix and tick."""
    a,b,c,d=(v.double() for v in (v00,v10,v01,v11))
    fo0=b-a;fo1=d-c
    son0=c-a;son1=d-b
    mixed=fo1-fo0
    torch.testing.assert_close(mixed,son1-son0,atol=1e-12,rtol=1e-12)
    den=_norm(fo0)+_norm(son0)
    return dict(fo_without_son_l2=_norm(fo0),fo_with_son_l2=_norm(fo1),
        son_without_fo_l2=_norm(son0),son_with_fo_l2=_norm(son1),
        interaction_l2=_norm(mixed),interaction_relative=(_norm(mixed)/den if den else None),
        joint_l2=_norm(d-a),
        son_zero_without_fo=torch.equal(c,a),son_zero_with_fo=torch.equal(d,b),
        fo_zero_without_son=torch.equal(b,a),fo_zero_with_son=torch.equal(d,c))


def _factorial(arms):
    results=[]
    rows=[arms[k]['rows'] for k in ('00','10','01','11')]
    for a,b,c,d in zip(*rows):
        group=(a,b,c,d)
        assert all(r['position']==a['position'] and r['prefix']==a['prefix'] for r in group)
        equal_ticks=all(r['frames']['ticks']==a['frames']['ticks'] for r in group)
        channels={k:_contrast(*(r[k] for r in group)) for k in ('score','feature','read')}
        if equal_ticks:
            channels.update({k:_contrast(*(r[k] for r in group)) for k in ('fo_input','fo_output','fo_h_t')})
            channels.update({f'physical_{k}':_contrast(*(r['frames'][k] for r in group))
                             for k in ('spikes','ff','mesh','route')})
        channels.update({f'end_{k}':_contrast(*(r['dynamics'][k] for r in group))
                         for k in a['dynamics']})
        if all(r['commit'] is not None for r in group):
            channels.update({f'post_commit_{k}':_contrast(*(r['commit']['post'][k] for r in group))
                             for k in ('son_thought','son_v','son_r')})
        # Destination identity is categorical; compare equality/count only,
        # not arithmetic interaction of source labels.
        comparisons={name:_pair([group[i]],[group[j]])[0] for name,i,j in
                     [('fo_without_son',0,1),('son_without_fo',0,2),
                      ('fo_with_son',2,3),('son_with_fo',1,3)]}
        results.append(dict(position=a['position'],prefix=a['prefix'],
                            equal_ticks=equal_ticks,all_eventful=all(r['eventful'] for r in group),
                            channels=channels,comparisons=comparisons))
    return results


def _summarize(r):
    # Reuse R07 receipt representation, replacing added tensors with hashes
    # and direct per-tick scalar physical observer receipts.
    clean={k:v for k,v in r.items() if k not in ('fo_input','fo_output','fo_h_t','fo_receipts','commit')}
    out=_summary(clean)
    out.update(fo_output_sha=data_sha256(r['fo_output']),
               fo_receipts=[{k:v for k,v in f.items() if k not in ('input','output','h_t')}|dict(
                   input_sha=data_sha256(f['input']),output_sha=data_sha256(f['output']),
                   h_t_sha=data_sha256(f['h_t']),input_l2=_norm(f['input']),output_l2=_norm(f['output']))
                   for f in r['fo_receipts']])
    if r['commit'] is not None:
        com=r['commit'];post=com['post']
        v=com['verdict']
        out['commit']={**com,'post':{k:x for k,x in post.items() if not torch.is_tensor(x)}
                       |{k+'_sha':data_sha256(x) for k,x in post.items() if torch.is_tensor(x)},
                       'verdict':({**v,'trn_column_gain_modulation':v['trn_column_gain_modulation'].tolist()}
                                  if v is not None else None)}
    else:
        out['commit']=None
    return out


def study(seed,capacitance):
    core=fixture(seed,capacitance=capacitance,ff_strength=2.,dwell=6)
    assert core.decode_token(PRESCRIBED[0]).strip()=='.'
    anchor=data_sha256(core.export_runtime_state())
    prepared,free,free_meta=_capture_free(core)
    arms={name:_arm(core,prepared,fo=fo,son=son) for name,(fo,son) in ARMS.items()}
    # Uninstrumented R07 all/none paths verify our separated commit and FO
    # observer are not doing work on the native trajectory themselves.
    reference={}
    for name,commit in [('00',False),('11',True)]:
        ref=_replay(core,prepared,PRESCRIBED,commit=commit,allow_terminal_score_override=True)
        actual=arms[name]
        pair=_pair(ref['rows'],actual['rows'])
        assert len(pair)==len(ref['rows'])==len(actual['rows'])
        assert all(r['physical_equal'] and r['native_scores_exact'] and r['end_dynamics_equal']
                   and r['son_state_equal'] for r in pair)
        assert ref['arm_end_sha']==actual['end_sha']
        reference[name]=dict(end_state_exact=True,actual_ticks=ref['actual_ticks'],comparisons=pair)
    result=_factorial(arms)
    assert anchor==data_sha256(core.export_runtime_state())
    return dict(seed=seed,capacitance=capacitance,prescribed=list(PRESCRIBED),
                anchor_sha=anchor,restored_sha=data_sha256(core.export_runtime_state()),
                prepared_sha=data_sha256(prepared['state']),prepared_tick=prepared['tick'],
                actual_ticks=2*free_meta['final_tick']+sum(x['actual_ticks'] for x in arms.values())+
                             sum(x['actual_ticks'] for x in reference.values()),
                free_positive_control=dict(selected=free_meta['selected'],finish=free_meta['finish'],
                                           observer_transparent=free_meta['plain_observer_final_state_equal']),
                reference_parity=reference,
                arms={k:{**v,'rows':[_summarize(r) for r in v['rows']]} for k,v in arms.items()},
                factorial=result,release_permitted=False,
                train_or_inference_policy_change=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=dict(experiment='actual native 2x2 FO/SON branch commit factorial',
                studies=[study(19,.1),study(73,1.)])
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
