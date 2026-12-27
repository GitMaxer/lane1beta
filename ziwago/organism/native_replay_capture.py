"""Bounded same-recipient F0 capture using the real teacher-forcing entry point.

One complete canonical answer plus EOS per case; independent alternative labels
are attached after physical observations. No installation or live learning.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import torch

from ziwago.cognition.language.trace_capture import capture_native_observations, observations_to_frozen_replay
from ziwago.cognition.language.eos_objective import classify_eos_prefix, UNKNOWN
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trainer_handoff import data_sha256


@dataclass(frozen=True)
class NativeReplayCase:
    case_id: str
    family_id: str
    prompt: str
    response: str
    # None means unknown EOS semantics; otherwise explicit complete acceptable
    # answer set supplied by independent corpus author, including canonical.
    acceptable_responses: tuple[str,...] | None = None


def _zone_capture_counts_reference(zone_evidence,z):
    exposure=torch.zeros(z,dtype=torch.long);eventful=exposure.clone()
    for row in zone_evidence:
        for frame in row['frames']:
            exposure+=frame['exposed'].long()
            eventful+=frame['spikes'].any(-1).long()
    return exposure,eventful


def _zone_capture_counts_packed(zone_evidence,z):
    """Count complete physical receipts using bounded exact integer reduction.

    Inputs are the independently owned CPU bool tensors from native capture.
    Only batch those canonical records, preserving reference behavior for
    any unusual internal caller. Do not retain, modify or sample the frames.
    """
    exposure=torch.zeros(z,dtype=torch.long);eventful=exposure.clone()
    masks=[];rasters=[];cells=0
    def flush():
        nonlocal cells
        if not masks:return
        exposure.add_(torch.stack(masks).sum(0,dtype=torch.long))
        eventful.add_(torch.stack(rasters).any(-1).sum(0,dtype=torch.long))
        masks.clear();rasters.clear();cells=0
    for row in zone_evidence:
        for frame in row['frames']:
            mask,spikes=frame['exposed'],frame['spikes']
            if (type(mask) is not torch.Tensor or type(spikes) is not torch.Tensor
                    or mask.shape!=(z,) or spikes.ndim!=2 or spikes.shape[0]!=z
                    or mask.device.type!='cpu' or spikes.device.type!='cpu'
                    or mask.layout!=torch.strided or spikes.layout!=torch.strided
                    or mask.dtype!=torch.bool or spikes.dtype!=torch.bool
                    or spikes.numel()>4*1024*1024):
                return _zone_capture_counts_reference(zone_evidence,z)
            if masks and (spikes.shape!=rasters[-1].shape or len(masks)>=64
                          or cells+spikes.numel()>4*1024*1024):
                flush()
            masks.append(mask);rasters.append(spikes);cells+=spikes.numel()
    flush()
    return exposure,eventful


def _zone_capture_counts(zone_evidence,z):
    # Short receipt windows favor the existing simple loop. The packed CPU
    # arm only amortizes its allocation overhead on longer receipts.
    if sum(len(row['frames']) for row in zone_evidence)<32:
        return _zone_capture_counts_reference(zone_evidence,z)
    return _zone_capture_counts_packed(zone_evidence,z)


def capture_native_replay_cases(core,cases,*,anchor_path,anchor_receipt,
                                max_positions=2048,max_physical_ticks=65536,max_seconds=300.,
                                disposable=False,capture_zones=False,max_zone_cells=8388608,verify_destination_support=False):
    """Return frozen batch + measured receipt. Optional tensor-valued physical
    evidence is separate from the F0 batch; no token-level parity claim.
    Limits are cooperative per case except zone cell cap before each copy."""

    if disposable is not True:
        raise ValueError('Explicit disposable same-recipient capture required')
    if (type(max_positions) is not int or max_positions<1 or type(max_physical_ticks) is not int
            or max_physical_ticks<1 or type(max_seconds) not in (int,float)
            or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Invalid native capture budget')
    if type(capture_zones) is not bool or type(verify_destination_support) is not bool or type(max_zone_cells) is not int or max_zone_cells<1:
        raise ValueError('Invalid physical zone evidence budget')
    cases=tuple(cases)
    if (not cases or any(type(c) is not NativeReplayCase or
                        any(not isinstance(x,str) or not x.strip()
                            for x in (c.case_id,c.family_id,c.prompt,c.response))
                        for c in cases) or len({c.case_id for c in cases})!=len(cases)):
        raise ValueError('Explicit unique native capture cases required')
    started=time.monotonic()
    def check_time():
        if time.monotonic()-started>=max_seconds:
            raise TimeoutError('Native capture budget exhausted; no partial batch')
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    source=export_native_bundle(core);anchor=source['original']
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED' or proof.get('anchor')!=anchor:
        raise ValueError('Exact native capture anchor required')
    loop=core.spiking_language_loop
    if not core.life.cfg.language_full_window:
        raise ValueError('Capture requires complete configured native language windows')
    eos=core.eos_token_id
    if type(eos) is not int or eos not in loop.token_to_col:
        raise ValueError('Native EOS not registered')
    prepared=[]
    # Encoding can populate the process-local GPT-2 BPE memo cache, which
    # is part of the exact native runtime snapshot. Prepare answer/alternative
    # IDs under the existing read-only transaction before any physical ticks.
    # This is not a cache omission or a new anchor.
    with core.evaluation_context():
        for c in cases:
            answer=tuple(core.encode_text(c.response))
            if (not answer or len(answer)>=core.dendritic_plateau_readout.max_pos
                    or eos in answer or any(t not in loop.token_to_col for t in answer)):
                raise ValueError('Native capture needs complete registered response with EOS room')
            if c.acceptable_responses is None:
                alts=None
            else:
                if (not isinstance(c.acceptable_responses,tuple) or
                        any(not isinstance(a,str) or not a.strip() for a in c.acceptable_responses)):
                    raise ValueError('Explicit complete accepted responses required')
                alts=tuple(tuple(core.encode_text(x)) for x in c.acceptable_responses)
                if answer not in alts or any(not a or eos in a for a in alts):
                    raise ValueError('Canonical response must belong to complete alternatives without EOS')
            prepared.append((c,answer,alts))
        if sum(len(a)+1 for _,a,_ in prepared)>max_positions:
            raise ValueError('Native capture position budget exceeded')
    if export_native_bundle(core)['export_sha256']!=source['export_sha256']:
        raise RuntimeError('Native capture source changed during case preflight')
    rows=[];ids=[];families=[];targets=[];classes=[];receipts=[];used_ticks=0
    base_tick=anchor['physical_tick'];zone_cells=0;zone_evidence=[]
    for case,answer,alts in prepared:
        check_time()
        if int(core.chemistry.tick)!=base_tick:
            raise ValueError('Native capture did not begin at exact physical anchor')
        with capture_native_observations(loop,capture_zones=capture_zones,
                max_zone_cells=max(1,max_zone_cells-zone_cells),verify_destination_support=verify_destination_support) as cap:
            result=core.teacher_forced_likelihood(case.prompt,case.response,native_trace_diagnostics=True)
        obs=cap.observations
        content=result.get('token_rank_trace',[]); term=result.get('termination',{})
        expected=answer+(eos,)
        if (result.get('available') is not True or term.get('available') is not True
                or len(content)!=len(answer) or len(obs)!=len(expected)
                or tuple(x.get('gold_token_id') for x in content)!=answer or term.get('target_token')!=eos
                or result.get('start_physical_tick')!=base_tick or int(core.chemistry.tick)!=base_tick):
            raise ValueError('Native capture target/clock/termination mismatch')
        physical=result.get('measured_physical_ticks')
        frames=[t for o in obs for t in o.tick_ids]
        if (type(physical) is not int or physical<len(frames) or not frames
                or frames[-1]!=base_tick+physical or frames[0]<=base_tick
                or frames!=list(range(frames[0],frames[-1]+1))):
            raise ValueError('Native capture incomplete physical trace')
        for o,score in zip(obs,[*content,term]):
            observed_event=score.get('mesh_event_available',score.get('decision_available'))
            if observed_event is not o.eventful or tuple(score.get('physical_tick_ids',()))!=o.tick_ids:
                raise ValueError('Native capture feature/decision evidence mismatched')
        used_ticks+=physical
        if used_ticks>max_physical_ticks:
            raise ValueError('Physical capture budget exceeded; no partial batch')
        for i,(ob,target) in enumerate(zip(obs,expected)):
            rows.append(ob);ids.append(f'{case.case_id}:{i}');families.append(case.family_id);targets.append(target)
            if capture_zones:
                if ob.zone_frames is None:raise ValueError('Missing requested native zone evidence')
                zone_cells+=sum(f['spikes'].numel() for f in ob.zone_frames)
                if zone_cells>max_zone_cells:raise ValueError('Physical zone capture budget exceeded')
                zone_evidence.append({'position_id':ids[-1],'frames':ob.zone_frames})
            classes.append(UNKNOWN if alts is None else classify_eos_prefix(answer,alts,i))
        receipts.append({'case_id':case.case_id,'physical_ticks':physical,
                         'response_positions':len(expected),'eventful':sum(o.eventful for o in obs),
                         'content':content,'termination':term})
    if export_native_bundle(core)['export_sha256']!=source['export_sha256']:
        raise RuntimeError('Native capture source changed after rollback')
    batch=observations_to_frozen_replay(rows,case_ids=ids,family_ids=families,targets=torch.tensor(targets),
                                        eos_class=torch.tensor(classes))
    check_time()
    from ziwago.cortex.trace_frozen_replay import _payload
    receipt={'status':'CAPTURED_NOT_ACCEPTED','anchor':anchor,'source_restored':True,
                   # Disclosure only: this pins the existing measurement
                   # policy, not production-equivalent trajectory evidence.
                   'capture_protocol': {
                       'id': 'native_teacher_forced_likelihood.v1',
                       'release_fast_adaptation': False,
                       'prefix_commit_protocol': 'reference_prefix_no_production_branch_commit',
                       'fo_phrase_boundary_feedback': False,
                       'son_reset_and_observe': False,
                       'production_route_parity_verified': False,
                   },
                   'case_count':len(cases),'positions':len(rows),'eventful_positions':sum(x.eventful for x in rows),
                   'physical_ticks_including_prefill':used_ticks,'capture_seconds_including_preflight':time.monotonic()-started,
                   'cases_sha256':data_sha256([vars(c) for c in cases]),'batch_sha256':data_sha256(_payload(batch)),'case_receipts':receipts,
                   'no_live_learning':True,'assimilation_claimed':False,'structural_destination_support_checked':verify_destination_support}
    if capture_zones:
        z=loop.moe_cortex.n_columns
        exposure,eventful=_zone_capture_counts(zone_evidence,z)
        receipt['zone_capture']={'evidence':zone_evidence,'sha256':data_sha256(zone_evidence),
            'zone_cells':zone_cells,'exposed_ticks_by_zone':exposure.tolist(),
            'spiking_ticks_by_zone':eventful.tolist(),'covers_all_zones':bool(exposure.all()),
            'prefill_included':False,'semantics':'physical dwells only; dormant not an observed zero'}
    return batch,receipt


def capture_native_replay_split(core, train_cases, dev_cases, *, anchor_path, anchor_receipt,
                                max_train_positions=2048,max_dev_positions=1024,
                                max_physical_ticks=65536,max_seconds=300.,disposable=False,verify_destination_support=False):
    """Precheck identifiers, families and verbatim prompt/answer leakage across splits.

    Semantic dedup must still be done by the corpus compiler. This helper is
    explicitly not a reserve evaluator, and never opens reserve rows.
    """
    train,dev=tuple(train_cases),tuple(dev_cases)
    if not train or not dev or any(type(c) is not NativeReplayCase for c in train+dev):
        raise ValueError('Explicit train/dev native cases required')
    normalized=lambda x:' '.join(x.casefold().split())
    if ({c.case_id for c in train}&{c.case_id for c in dev}
            or {c.family_id for c in train}&{c.family_id for c in dev}
            or {normalized(c.prompt) for c in train}&{normalized(c.prompt) for c in dev}):
        raise ValueError('Train/dev native case or family leakage')
    started=time.monotonic()
    # Native BPE may collapse inputs differing in text or unknown characters.
    # A read-only native context prevents the precheck warming mutable caches.
    with core.evaluation_context():
        train_prompts={tuple(core.encode_text(c.prompt)) for c in train}
        dev_prompts={tuple(core.encode_text(c.prompt)) for c in dev}
    if not all(train_prompts|dev_prompts) or train_prompts&dev_prompts:
        raise ValueError('Train/dev native tokenized prompt leakage or empty input')
    remaining=max_seconds-(time.monotonic()-started)
    if remaining<=0:raise TimeoutError('No remaining budget after native input precheck')
    t,tr=capture_native_replay_cases(core,train,anchor_path=anchor_path,anchor_receipt=anchor_receipt,
        max_positions=max_train_positions,max_physical_ticks=max_physical_ticks,max_seconds=remaining,
        disposable=disposable,verify_destination_support=verify_destination_support)
    left_ticks=max_physical_ticks-tr['physical_ticks_including_prefill']
    left_seconds=max_seconds-(time.monotonic()-started)
    if left_ticks<1 or left_seconds<=0:
        raise TimeoutError('No remaining budget for native dev capture; no partial split')
    d,dr=capture_native_replay_cases(core,dev,anchor_path=anchor_path,anchor_receipt=anchor_receipt,
        max_positions=max_dev_positions,max_physical_ticks=left_ticks,max_seconds=left_seconds,
        disposable=disposable,verify_destination_support=verify_destination_support)
    from ziwago.cortex.trace_frozen_replay import replay_capture_sha256
    return t,d,{'status':'CAPTURED_NOT_ACCEPTED','train':tr,'dev':dr,
        'capture_sha256':replay_capture_sha256(anchor_receipt['anchor'],t,d),
        'physical_ticks_including_prefill':tr['physical_ticks_including_prefill']+dr['physical_ticks_including_prefill'],
        'capture_seconds':time.monotonic()-started,'reserve_evaluated':False,'release_permitted':False}
