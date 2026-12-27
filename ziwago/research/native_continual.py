"""Research native closed-loop and sequential projector retention receipts.

Training captures the actual production prefill at its first decoder call,
then uses explicit teacher-forced *training-only* prefixes. Free tests use
the existing strict native generation runner, not this capture path. No
forced EOS, vocabulary mask, output repair or external response decoder.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import wraps
from contextlib import contextmanager
import re
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.cognition.language.local_projector import LocalProjector
from .shared_probe import projector_binding

TRAIN_SPLITS=('old_train','new_train','continued_train')
TEST_SPLITS=('old_holdout','new_holdout','continued_holdout')


@dataclass(frozen=True)
class SequenceCase:
    case_id: str
    family_id: str
    prompt: str
    split: str
    target_ids: tuple[int,...]

    def __post_init__(self):
        if (any(not isinstance(v,str) or not v.strip() for v in (self.case_id,self.family_id,self.prompt))
                or self.split not in TRAIN_SPLITS+TEST_SPLITS or not isinstance(self.target_ids,tuple)
                or len(self.target_ids)<2 or any(type(t) is not int or t<0 for t in self.target_ids)):
            raise ValueError('invalid explicit sequence case')


def _validate_cases(cases,eos,vocab,allowed):
    cases=tuple(cases)
    if (type(eos) is not int or eos not in vocab or not cases
            or any(type(c) is not SequenceCase or c.split not in allowed
                   or c.target_ids[-1]!=eos or eos in c.target_ids[:-1]
                   or not set(c.target_ids)<=set(vocab) for c in cases)
            or len({c.case_id for c in cases})!=len(cases)
            or len({c.prompt for c in cases})!=len(cases)):
        raise ValueError('invalid sequence inventory, split or native EOS')
    return cases


def assert_disjoint_sequence_families(*groups):
    seen=set();prompts=set();ids=set()
    for group in groups:
        if not group or any(type(c) is not SequenceCase for c in group):raise ValueError('explicit sequence group required')
        current={c.family_id for c in group};p={c.prompt for c in group};i={c.case_id for c in group}
        if seen&current or prompts&p or ids&i or len(p)!=len(group) or len(i)!=len(group):
            raise ValueError('sequence family/prompt/case leakage')
        seen|=current;prompts|=p;ids|=i


@dataclass(frozen=True)
class TrainingCapture:
    case_id: str
    family_id: str
    split: str
    prefill_sha256: str
    vocabulary: tuple[int,...]
    coordinates_sha256: str
    features: torch.Tensor
    targets: torch.Tensor
    observed_positions: int
    physical_ticks: int
    eventless_positions: int

    def __post_init__(self):
        if (self.split not in TRAIN_SPLITS
                or any(not isinstance(x,str) or not x for x in (self.case_id,self.family_id))
                or any(not isinstance(x,str) or not re.fullmatch(r"[0-9a-f]{64}",x)
                       for x in (self.prefill_sha256,self.coordinates_sha256))
                or not isinstance(self.vocabulary,tuple) or len(set(self.vocabulary))!=len(self.vocabulary)
                or len(self.vocabulary)<2 or any(type(t) is not int or t<0 for t in self.vocabulary)
                or not isinstance(self.features,torch.Tensor) or not isinstance(self.targets,torch.Tensor)
                or self.features.device.type!="cpu" or self.targets.device.type!="cpu"
                or self.features.ndim!=2 or self.features.shape[1]<1
                or self.features.dtype not in (torch.float32,torch.float64)
                or self.targets.shape!=(len(self.features),) or self.targets.dtype!=torch.long
                or not set(self.targets.tolist())<=set(self.vocabulary)
                or not bool(torch.isfinite(self.features).all())
                or (len(self.features) and not bool((self.features.norm(dim=1)>0).all()))
                or type(self.observed_positions) is not int or self.observed_positions<1
                or type(self.eventless_positions) is not int or self.eventless_positions<0
                or type(self.physical_ticks) is not int or self.physical_ticks<self.observed_positions
                or self.observed_positions!=len(self.features)+self.eventless_positions):
            raise ValueError('invalid training capture')


def feature_coordinates(loop):
    """Attest decoder-coordinate metadata, not the complete physiology anchor."""
    fields={"architecture":loop.architecture_id,"width":loop.d_features,
            "vocabulary":list(loop.token_ids)}
    for name in ("decoder_axis","role_basis","event_correction","partner_gate","detail_gate","detail_pooling"):
        value=getattr(loop,name,None)
        if value is not None:fields[name]=value
    return data_sha256(fields)


def _native_prefill(core,prompt,*,query_preparation_mode="native"):
    """Observe actual first production call; do not provide any target."""
    if query_preparation_mode not in ("native","consistent","angle_control","sensory_unit","sensory_reliability","role_unit","role_marker","role_fixed","role_blacklist","scope_gate"):
        raise ValueError("Unsupported diagnostic query preparation")
    query_options={} if query_preparation_mode=="native" else {"query_preparation_mode":query_preparation_mode}
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);captured=[]
    @wraps(original)
    def observer(*args,**kwargs):
        query=args[0] if args else kwargs.get('q_vec')
        prefix=args[1] if len(args)>1 else kwargs.get('prefix')
        pos=args[2] if len(args)>2 else kwargs.get('pos')
        if not captured:
            if not isinstance(query,torch.Tensor) or list(prefix)!=[] or pos!=0:
                raise RuntimeError('first production prefill is not a native empty-prefix call')
            snapshot=core.export_runtime_state(reuse_tensors=True)
            query=query.detach().clone()
            captured.append((query,snapshot,data_sha256({'query':query,'snapshot':snapshot})))
        return original(*args,**kwargs)
    setattr(core,name,observer)
    try:
        result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,
             beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False,**query_options)
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)
    if len(captured)!=1 or result.get('generation_route')!='beam_decoder' or result.get('main_beam_entered') is not True:
        raise RuntimeError('production prefill did not reach sole native decoder')
    if query_options and result.get('query_preparation_mode')!=query_preparation_mode:
        raise RuntimeError('Native training query preparation receipt mismatch')
    if query_preparation_mode in ('sensory_unit','sensory_reliability'):
        receipt=result.get('research_sensory_reliability')
        if (not isinstance(receipt,dict) or receipt.get('profile_sha256')!=core.research_sensory_profile_sha256
                or receipt.get('mode')!=query_preparation_mode or receipt.get('decoder_logit_path') is not False):
            raise RuntimeError('missing physical sensory preparation receipt')
    if query_preparation_mode in ('role_unit','role_marker','role_fixed','role_blacklist','scope_gate'):
        receipt=result.get('research_role_boundary')
        if (not isinstance(receipt,dict) or receipt.get('profile_sha256')!=core.research_boundary_profile_sha256
                or receipt.get('mode')!=query_preparation_mode or receipt.get('decoder_logit_path') is not False):
            raise RuntimeError('missing physical role-boundary receipt')
        if query_preparation_mode=='scope_gate' and receipt.get('policy_sha256')!=core.research_scope_policy_sha256:
            raise RuntimeError('missing native scope policy receipt')
    query,snapshot,fingerprint=captured[0]
    if data_sha256({'query':query,'snapshot':snapshot})!=fingerprint:
        raise RuntimeError('production prefill capture changed during exploratory free step')
    return query,snapshot,fingerprint


@torch.no_grad()
def capture_training_sequence(core,case,*,query_preparation_mode="native"):
    """Real native prefill and subsequent training-only features; restores owner."""
    loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);eos=core.eos_token_id
    _validate_cases((case,),eos,vocab,TRAIN_SPLITS)
    before=data_sha256(core.export_runtime_state())
    binding=projector_binding(loop)
    coordinates=feature_coordinates(loop)
    xs=[];ys=[];ticks=0;eventless=0
    with core.evaluation_context():
        q,snapshot,fingerprint=_native_prefill(core,case.prompt,query_preparation_mode=query_preparation_mode)
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        if not torch.equal(torch.get_rng_state(),snapshot['rng']['torch']):
            raise RuntimeError('training prefill RNG restoration failed')
        for pos,target in enumerate(case.target_ids):
            start=core.chemistry.tick
            ids,logits,out,l5=core._language_token_distribution(q,list(case.target_ids[:pos]),pos,use_tdr=True)
            end=core.chemistry.tick
            frames=getattr(out,'zone_event_frames',())
            if (end<=start or [getattr(f,'tick_id',None) for f in frames]!=list(range(start+1,end+1))
                    or tuple(ids)!=vocab or logits.shape!=(len(vocab),) or not bool(torch.isfinite(logits).all())):
                raise RuntimeError('invalid native teacher-forward physical/score receipt')
            ticks+=end-start;loop=core.spiking_language_loop
            if type(loop.last_spike_nonzero) is not bool:raise RuntimeError('missing native event flag')
            if not loop.last_spike_nonzero:
                eventless+=1
                continue
            # Fit coordinates are what the one native W actually consumes.
            feature=loop.decoder_input(loop.last_features).detach().cpu().clone()
            if not bool(torch.isfinite(feature).all()) or not bool(feature.norm()):
                raise RuntimeError('invalid eventful native training feature')
            xs.append(feature);ys.append(target)
        if projector_binding(core.spiking_language_loop)!=binding or feature_coordinates(core.spiking_language_loop)!=coordinates:
            raise RuntimeError('projector or feature coordinates mutated during teacher-forward capture')
    if data_sha256(core.export_runtime_state())!=before:
        raise RuntimeError('training capture failed full owner rollback')
    features=torch.stack(xs) if xs else torch.empty((0,loop.d_features),dtype=loop.w_projector.dtype)
    return TrainingCapture(case.case_id,case.family_id,case.split,fingerprint,vocab,coordinates,features,
                           torch.tensor(ys,dtype=torch.long),len(case.target_ids),ticks,eventless)


def projector_statistics(loop,captures,*,ridge=.001):
    captures=tuple(captures)
    vocab=tuple(loop.token_ids); coordinates=feature_coordinates(loop)
    if (not captures or any(type(c) is not TrainingCapture or c.vocabulary!=vocab or c.coordinates_sha256!=coordinates or c.split not in TRAIN_SPLITS
                            for c in captures) or len({c.case_id for c in captures})!=len(captures)
            or len({c.prefill_sha256 for c in captures})!=len(captures)):
        raise ValueError('invalid/duplicate training captures')
    fit=LocalProjector(loop.d_features,vocab,ridge=ridge)
    for c in captures:
        fit.observe_batch(c.features,c.targets,torch.ones(len(c.targets),dtype=torch.bool))
    if not bool(fit.counts.any()):raise ValueError('no eventful training observations')
    return fit


@torch.no_grad()
def compute_projector_proposal(loop,captures,*,ridge=.001,previous=None,protected=()):
    """Use existing last-layer solver, return detached W and retention report.

    No owner writes. Selective margins bind only correctly classified old
    captured training events; independent closed-loop holdout is measured
    separately. A failed constrained solver must be handled as abstention.
    """
    fit=projector_statistics(loop,captures,ridge=ridge)
    proposal_owner=type('DetachedProjector',(),{})()
    proposal_owner.token_ids=list(loop.token_ids)
    proposal_owner.w_projector=loop.w_projector.detach().clone()
    if previous is not None:
        protected=tuple(protected)
        if (not protected or any(type(c) is not TrainingCapture or c.vocabulary!=tuple(loop.token_ids)
                                or c.coordinates_sha256!=feature_coordinates(loop)
                                for c in protected)):
            raise ValueError('explicit protected training captures required')
        x=torch.cat([c.features for c in protected]);labels=torch.cat([c.targets for c in protected]).tolist()
        fit.retain(previous,list(loop.token_ids),x,labels)
    elif protected:
        raise ValueError('protected references require a previous projector')
    # Unseen fixture vocabulary columns are retained as full competitors;
    # solve the actual existing centered one-hot local objective.
    fit.commit(proposal_owner,require_full_support=False)
    return {'candidate':proposal_owner.w_projector,'support':fit.counts.tolist(),
            'retention':getattr(fit,'last_retention',None),'execution_permitted':False}


@contextmanager
def _observe_rollout_control(core,control):
    """Attach the pre-Mesh-only research control to actual decoder calls.

    The native strict observer remains outside this adapter and validates the
    real forward, chosen token, EOS and physical clocks. No expected token is
    passed to the adapter; native score vectors are returned unchanged.
    """
    receipts=[]
    if control is None:
        yield receipts
        return
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    @wraps(original)
    def observed(*args,**kwargs):
        if "research_shared_control" in kwargs:
            raise ValueError("unexpected nested free-rollout gain control")
        result=original(*args,**kwargs,research_shared_control=control)
        report=core._last_mesh_context.get("research_shared_control")
        if not isinstance(report,dict) or report.get("decoder_logit_path") is not False:
            raise RuntimeError("native pre-Mesh control receipt missing")
        receipts.append(dict(report))
        return result
    setattr(core,name,observed)
    try:yield receipts
    finally:
        if had:setattr(core,name,prior)
        elif name in vars(core):delattr(core,name)


def score_closed_loop(core,cases,*,max_tokens=4,research_policy=None,query_preparation_mode="native"):
    """Use existing strict real surface-generation runner; score exact IDs.

    Optional frozen calibration policy is binding-checked and evaluated only
    on disjoint free families; no search, per-token labels or logits altered.
    """
    vocab=tuple(core.spiking_language_loop.token_ids);eos=core.eos_token_id
    cases=_validate_cases(cases,eos,vocab,TEST_SPLITS)
    before=data_sha256(core.export_runtime_state())
    refs=[GenerationCase(c.case_id,c.family_id,c.prompt,(core.decode_tokens(list(c.target_ids[:-1])).strip(),)) for c in cases]
    control=None
    if research_policy is not None:
        from .shared_calibration import CalibrationPolicy
        if type(research_policy) is not CalibrationPolicy:
            raise ValueError("explicit frozen calibration policy required")
        if (set(research_policy.fit_families)&{c.family_id for c in cases}
                or set(research_policy.fit_case_ids)&{c.case_id for c in cases}):
            raise ValueError("free-rollout family or case leakage")
        control=research_policy.control_for(projector_binding(core.spiking_language_loop))
    with _observe_rollout_control(core,control) as intervention_receipts:
        raw=run_native_generation_probe(core,refs,max_tokens=max_tokens,query_preparation_mode=query_preparation_mode)
    if not raw.get('observed_rollout_receipts_verified'):raise RuntimeError('missing strict free rollout receipt')
    if control is not None and len(intervention_receipts)!=sum(len(row['raw_decisions']) for row in raw['rows']):
        raise RuntimeError("free-rollout gain observations disagree with actual native decisions")
    rows=[]
    for case,row in zip(cases,raw['rows']):
        if row['case_id']!=case.case_id or not row.get('native_surface_verified'):
            raise RuntimeError('native rollout identity mismatch')
        observed=tuple(row['decision_ids'])
        exact=(observed==case.target_ids and row['finish_reason']=='learned_eos' and not row['eventless_decisions'])
        first=bool(observed and observed[0]==case.target_ids[0])
        prefix_correct=sum(a==b for a,b in zip(observed,case.target_ids))
        rows.append({'case_id':case.case_id,'family_id':case.family_id,'split':case.split,
                     'expected_ids':case.target_ids,'decision_ids':observed,
                     'expected_tokens':len(case.target_ids),'compared_tokens':max(len(observed),len(case.target_ids)),
                     'position_correct':prefix_correct,'first_correct':first,'completed_exact':exact,
                     'learned_eos':row['learned_eos'],'immediate_eos':row['immediate_eos'],
                     'finish_reason':row['finish_reason'],'physical_ticks':row['physical_ticks'],
                     'eventless_decisions':row['eventless_decisions'],'observed_output':row['observed_output'],
                     'raw_decisions':row['raw_decisions'],
                     **({'research_sensory_reliability':row['research_sensory_reliability']}
                        if 'research_sensory_reliability' in row else {}),
                     **({'research_role_boundary':row['research_role_boundary']}
                        if 'research_role_boundary' in row else {})})
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('free rollout owner rollback failed')
    return {'rows':rows,'cases':len(rows),'exact':sum(r['completed_exact'] for r in rows),
            'first_correct':sum(r['first_correct'] for r in rows),'learned_eos':sum(r['learned_eos'] for r in rows),
            'immediate_eos':sum(r['immediate_eos'] for r in rows),'eventless':sum(bool(r['eventless_decisions']) for r in rows),
            'position_correct':sum(r['position_correct'] for r in rows),
            'compared_tokens':sum(r['compared_tokens'] for r in rows),
            'physical_ticks':sum(r['physical_ticks'] for r in rows),
            **({"research_policy_lambda":research_policy.overlap_lambda,
                "research_policy_receipts":intervention_receipts} if research_policy is not None else {}),
            **({'query_preparation_mode':query_preparation_mode} if query_preparation_mode!='native' else {}),
            'release_permitted':False}


def retention_compare(before,after):
    """Paired free-sequence retention, never call a zero baseline retained."""
    a={r['case_id']:r for r in before['rows']};b={r['case_id']:r for r in after['rows']}
    if (not a or len(a)!=len(before['rows']) or len(b)!=len(after['rows']) or set(a)!=set(b)
            or any((a[k]['family_id'],a[k]['split'],a[k]['expected_ids'])!=(b[k]['family_id'],b[k]['split'],b[k]['expected_ids']) for k in a)):
        raise ValueError('paired identical free-sequence inventory required')
    learned=sum(r['completed_exact'] for r in a.values())
    retained=sum(a[k]['completed_exact'] and b[k]['completed_exact'] for k in a)
    gained=sum(not a[k]['completed_exact'] and b[k]['completed_exact'] for k in a)
    lost=learned-retained
    return {'cases':len(a),'baseline_correct':learned,'retained_correct':retained,'lost_correct':lost,
            'newly_correct':gained,'retained_fraction':retained/learned if learned else None,
            'status':'measurable' if learned else 'no_baseline_competence',
            'eventless_delta':after['eventless']-before['eventless'],
            'eos_delta':after['learned_eos']-before['learned_eos'],
            'position_correct_delta':after['position_correct']-before['position_correct'],
            'release_permitted':False}


def continual_component_gate(retentions,acquisition):
    """Conservative closed-loop component criterion; never a release gate."""
    if not isinstance(retentions,(list,tuple)) or not retentions or not isinstance(acquisition,dict):
        raise ValueError('explicit paired retention and acquisition receipts required')
    reasons=[]
    for i,r in enumerate(retentions):
        if r['baseline_correct']==0:reasons.append(f'retention_{i}:no_baseline_competence')
        if r['lost_correct']>0:reasons.append(f'retention_{i}:lost_completed_sequence')
        if r['eventless_delta']>0:reasons.append(f'retention_{i}:eventless_regression')
        if r['eos_delta']<0:reasons.append(f'retention_{i}:eos_regression')
    if acquisition['cases']<1 or acquisition['exact']!=acquisition['cases']:
        reasons.append('incomplete_new_free_sequence_acquisition')
    if acquisition['eventless']>0:reasons.append('new_eventless_sequence')
    return {'component_candidate_pass':not reasons,'veto_reasons':reasons,
            'missing_release_evidence':['full_G3_anchor','real_corpus','native_online_learning','independent_free_language'],
            'release_permitted':False}
