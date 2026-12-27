"""Exact shared-target-state pre-Mesh cue intervention capture.

This is different from the source-initial-anchor trajectory comparison.
Every on/minus-one-cue arm begins inside a nested evaluation of one frozen
pretarget state and verifies complete byte/RNG restoration. The reference
prefix is advanced once on the unmodified native path. No logits are injected,
no label enters the forward call; only afterward is the independent target
scored. No event is not a negative label. Never releases a candidate.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import math
import time

from .cam_policy import CAMPolicy, _evaluation_trial

SOURCES=('readout','episodic','tdr','ca3')


def _identity(core):
    from ziwago.organism.trainer_handoff import data_sha256
    versions={}
    snapshot=core.export_runtime_state(reuse_tensors=True,versions=versions)
    digest=data_sha256(snapshot)
    if any(t._version!=v for t,v in versions.values()):raise RuntimeError('Receiver changed during state hash')
    return digest


def _bound_int(value,name):
    if type(value) is not int or value<1:raise ValueError(f'Invalid {name}')
    return value


def source_anchor_binding(anchor):
    from ziwago.organism.trainer_handoff import data_sha256
    keys=('runtime_sha256','runtime_source_sha256')
    if not isinstance(anchor,dict) or any(not isinstance(anchor.get(k),str) or len(anchor[k])!=64
            or any(c not in '0123456789abcdef' for c in anchor[k]) for k in keys):raise ValueError('Exact state and code anchor required')
    return data_sha256({k:anchor[k] for k in keys})


def _score(core,q,prefix,position,target):
    import torch
    from ziwago.cognition.language.eos_objective import native_eos_row
    before=int(core.chemistry.tick)
    # target is never supplied to the causal path, even for the EOS row.
    ids,logits,out,_=core._language_token_distribution(q.detach().clone(),list(prefix),position,
                                                        use_tdr=True,ablation={},capture_channel_norms=True)
    after=int(core.chemistry.tick)
    frame_ticks=[int(f.tick_id) for f in out.zone_event_frames]
    if (after<=before or frame_ticks!=list(range(before+1,after+1))):
        raise ValueError('Target step lacks complete chronological physical window')
    ledger=getattr(core,'last_chemistry_actuation',{}).get('evidence_ledger')
    if not isinstance(ledger,dict) or type(ledger.get('mesh_event_available')) is not bool or ledger.get('position')!=position:
        raise ValueError('Missing actual target-step event receipt')
    event=ledger['mesh_event_available']
    expected=list(core.spiking_language_loop.token_ids)
    if event and (ids!=expected or logits.shape!=(len(expected),) or not bool(torch.isfinite(logits).all()) or target not in ids):
        raise ValueError('Eventful native step requires complete registered vocabulary')
    data={'position':position,'gold_token_id':target,'eventful':event,'target_nll':None,'target_rank':None,
          'winner_token_id':None,'reason':ledger.get('decision_status'),'physical_ticks':after-before,
          'physical_tick_ids':frame_ticks,'mesh_context':copy.deepcopy(getattr(core,'_last_mesh_context',{}) or {})}
    if event:
        col=ids.index(target); values=logits.detach().double(); others=torch.arange(len(ids),device=values.device)
        nll=float(torch.logsumexp(values-values.max(),0)+(values.max()-values[col]))
        if not math.isfinite(nll):raise ValueError('Nonfinite target NLL')
        data.update(target_nll=nll,target_rank=1+int(((values>values[col])|((values==values[col])&(others<col))).sum()),
                    winner_token_id=int(ids[int(values.argmax())]),raw_eos=native_eos_row(ids,logits,core.eos_token_id,eventful=True))
    return data


def capture_cam_source_pairs(core,cases,*,anchor_path,anchor_receipt,disposable=False,
                             max_positions=128,max_physical_ticks=32768,max_seconds=300.):
    """Capture true same-target-step rows for calibration, not free-run proof.

    Provide only train/dev capture cases with independently attributed families.
    The activity ledger includes every unscored/missing exposure. Budgets are
    cooperative; exceeding them rejects the entire report after exact rollback.
    """
    from ziwago.organism.native_replay_capture import NativeReplayCase
    from ziwago.organism.trace_anchor import preflight_trace_anchor
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.evaluation.mesh_source_reliability import build_target_step_source_pairs
    if disposable is not True:raise ValueError('Explicit disposable receiver required')
    _bound_int(max_positions,'max_positions');_bound_int(max_physical_ticks,'max_physical_ticks')
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Invalid wall-time budget')
    cases=tuple(cases)
    if (not cases or any(type(c) is not NativeReplayCase or any(not isinstance(k,str) or not k.strip() for k in (c.case_id,c.family_id,c.prompt,c.response)) for c in cases)
            or len({c.case_id for c in cases})!=len(cases)):
        raise ValueError('Require unique explicit native case/family identities')
    start=time.monotonic(); used=0; positions=0; attempts=[]; pairs=[]
    if not bool(core.life.cfg.language_full_window):raise ValueError('Complete configured native language windows required')
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified exact native anchor')
    anchor=proof['anchor']; pinned=anchor['runtime_sha256']; source=anchor['runtime_source_sha256'];binding=source_anchor_binding(anchor)
    def assert_anchor():
        if _identity(core)!=pinned:raise RuntimeError('Full receiver runtime bytes not restored')
        if int(core.chemistry.tick)!=anchor['physical_tick']:raise RuntimeError('Full receiver physical clock not restored')
        if runtime_source_sha256()!=source:raise RuntimeError('Runtime source identity changed during capture')
    def check_budget():
        if used>max_physical_ticks or time.monotonic()-start>=max_seconds:raise TimeoutError('No partial source calibration report: budget exhausted')
    assert_anchor()
    try:
        # All labeling preparation is reversible and cannot contaminate the native query.
        prepared=[]; prompts={}
        with core.evaluation_context(strict_content=True):
            for case in cases:
                prompt=tuple(core.encode_text(case.prompt));response=tuple(core.encode_text(case.response))
                if (not prompt or not response or len(response)>=core.dendritic_plateau_readout.max_pos or core.eos_token_id in response
                        or any(t not in core.spiking_language_loop.token_to_col for t in (*response,core.eos_token_id))):
                    raise ValueError('Native case needs registered content and EOS room')
                old=prompts.setdefault(prompt,case.family_id)
                if old!=case.family_id:raise ValueError('Tokenized prompt aliases across declared families')
                prepared.append((case,prompt,response))
        assert_anchor()
        if sum(len(r)+1 for _,_,r in prepared)>max_positions:raise ValueError('Position budget exceeded before execution')
        for case,prompt,response in prepared:
            assert_anchor(); check_budget()
            with core.evaluation_context(strict_content=True):
                begin=int(core.chemistry.tick)
                q_raw=core.compute_stimulus_vec64(list(prompt))
                q,poles,_=core._prepare_language_query(case.prompt,q_raw,use_ngrams=False,fast=True)
                q=core._decoder_query(q,poles).detach().clone();used+=int(core.chemistry.tick)-begin
                for pos,target in enumerate((*response,core.eos_token_id)):
                    prefix=response[:pos]; outer=_identity(core); inner=None;rows={}
                    policies={'on':CAMPolicy(),**{s:CAMPolicy(**{f'{s}_gain':0.}) for s in SOURCES}}
                    for name,policy in policies.items():
                        check_budget()
                        if _identity(core)!=outer:raise RuntimeError('Pretarget outer state changed')
                        with core.evaluation_context(strict_content=True):
                            state=_identity(core)
                            if inner is None:inner=state
                            elif state!=inner:raise RuntimeError('Matched intervention starts from different full runtime bytes')
                            with _evaluation_trial(core,policy,_nested=True) as intervention:
                                row=_score(core,q,prefix,pos,target)
                            used+=row['physical_ticks']
                        if _identity(core)!=outer:raise RuntimeError('Target-step restore failed')
                        row.update(pretarget_state_id=state,snapshot_restored=True,interventions=dict(intervention))
                        rows[name]=row
                    # Explicitly retain all attempts, even if the builder abstains on an eventless arm.
                    compiled=build_target_step_source_pairs({s:{'on':[rows['on']],'off':[rows[s]]} for s in SOURCES},
                                                           prompt_group_id=case.family_id,group_identity='semantic_family')
                    for row in compiled:
                        off=rows[row['source']]
                        row.update(case_id=case.case_id,source_anchor_sha256=binding,
                            capture={'state_id_kind':'runtime_state_sha256','on_restored_state_id':inner,
                                     'off_restored_state_id':off['pretarget_state_id'],'on_eventful':rows['on']['eventful'],
                                     'off_eventful':off['eventful']})
                    pairs.extend(compiled);positions+=1
                    # Baseline actual prefix advance once, unmodified, on the outer owner.
                    # No oracle selection is used to pick the next state; reference prefix only.
                    advance=None
                    if pos<len(response):
                        check_budget();advance=_score(core,q,prefix,pos,target);used+=advance['physical_ticks']
                        # Compare the declared prefix policy with its independent baseline observation.
                        for k in ('eventful','target_nll','target_rank','winner_token_id','physical_tick_ids'):
                            if advance[k]!=rows['on'][k]:raise RuntimeError('Repeated unmodified prefix path did not reproduce baseline')
                    attempts.append({'case_id':case.case_id,'family_id':case.family_id,'position':pos,'pretarget_state_id':inner,
                                     'arms':rows,'prefix_repeated_and_matched':advance is not None,
                                     'scored_pair_count':len(compiled)})
                    check_budget()
            assert_anchor()
    finally:assert_anchor()
    return {'schema':'ziwago.cam_source_pair_capture.v1','status':'SAME_TARGET_STEP_DIAGNOSTIC_NOT_ACCEPTED',
            'source_anchor_sha256':binding,'runtime_sha256':pinned,'runtime_source_sha256':source,
            'cases_sha256':data_sha256([asdict(c) for c in cases]),'case_count':len(cases),'positions':positions,
            'physical_ticks':used,'seconds':time.monotonic()-start,'attempted_arm_count':5*positions,
            'scored_pair_count':len(pairs),'unscored_pair_count':4*positions-len(pairs),
            'attempts':attempts,'source_reliability_pairs':pairs,'anchor_restored':True,
            'intervention_scope':'single_target_step_given_shared_prefix','teacher_forced_prefix_only':True,
            'release_permitted':False,'assimilation_claimed':False}
