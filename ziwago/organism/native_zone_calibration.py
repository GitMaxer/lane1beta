"""Conservative bridge from measured native dwells to approximate F1 inputs.

The true per-zone afferents and physical ticks remain in the capture artifact.
F1 has one recurrent step per token, not per physical frame. First-tick
router input and average rate over *exposed* physical ticks are an explicit
approximation, never a proof of native trajectory equivalence.
"""
from __future__ import annotations

import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.cortex.trace_frozen_replay import _payload,_prepare
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.cognition.language.trace_corpus import CompiledCorpus,_record_stream_digest
from dataclasses import asdict


@torch.no_grad()
def compile_native_zone_calibration(core,batch,cases,receipt,corpus):
    """Pin exact same-recipient, compiled train-only corpus and physical evidence."""
    cases=tuple(cases)
    if (not isinstance(corpus,CompiledCorpus) or not cases
        or any(type(c) is not NativeReplayCase for c in cases)
        or len({c.case_id for c in cases})!=len(cases)
        or corpus.manifest.get('tokenizer_sha256')!=core.tokenizer_sha256
        or corpus.manifest.get('records_sha256')!=_record_stream_digest(asdict(r) for r in corpus.records)):
        raise ValueError('Exact compiled native fit corpus required')
    corpus.verify_disjoint()
    original=export_native_bundle(core);zone=receipt.get('zone_capture',{})
    if (receipt.get('status')!='CAPTURED_NOT_ACCEPTED' or original['original']!=receipt.get('anchor')
        or data_sha256([vars(c) for c in cases])!=receipt.get('cases_sha256')
        or data_sha256(_payload(batch))!=receipt.get('batch_sha256')
        or not isinstance(zone.get('evidence'),list) or data_sha256(zone['evidence'])!=zone.get('sha256')):
        raise ValueError('Native physical calibration capture identity mismatch')
    loop=core.spiking_language_loop;z,n=original['original']['topology']
    # Reconstruction is a validity control (tolerance-close), not the
    # actual observed F1 response target. Apply the native decoder axis to
    # separately captured post-role input exactly once at native score dtype.
    with torch.autocast(device_type=loop.w_projector.device.type,enabled=False):
        reconstructed,_,_,_,_=_prepare(batch,loop,loop.w_projector.device)
        observed=loop.decoder_input(batch.captured_post_role.detach().to(loop.w_projector.device)).detach().to(loop.w_projector)
    error=(observed.double()-reconstructed.to(loop.w_projector).double()).abs().amax()
    if not bool(torch.isfinite(observed).all() and torch.isfinite(error)):
        raise ValueError('Unrepresentable actual native calibration read')
    read=observed.cpu()
    by_key={r.key:r for r in corpus.shard('train')}
    zone_rows=zone['evidence']
    if len(zone_rows)!=len(batch.case_ids) or [r.get('position_id') for r in zone_rows]!=list(batch.case_ids):
        raise ValueError('Physical calibration position inventory mismatch')
    offset=0;traces=[]
    for c in cases:
        r=by_key.get(c.case_id)
        if r is None or c.family_id!=r.component_id or c.prompt!=r.raw.prompt or c.response!=r.response:
            raise ValueError('Physical calibration must match actual train record and family')
        aff=[];rates=[];exposed=[];features=[]
        targets=r.teacher.answer_ids+(core.eos_token_id,)
        for i,target in enumerate(targets):
            if (offset>=len(zone_rows) or batch.case_ids[offset]!=f'{r.key}:{i}'
                or batch.family_ids[offset]!=r.component_id or int(batch.targets[offset])!=target):
                raise ValueError('Native physical target sequence mismatch')
            frames=zone_rows[offset]['frames']
            ticks=batch.tick_ids[offset][batch.tick_ids[offset]>=0].tolist()
            if not frames or [f.get('tick_id') for f in frames]!=ticks:
                raise ValueError('Physical calibration clock mismatch')
            for f in frames:
                e,s,x,u=(f[k] for k in ('exposed','spikes','zone_afferents','router_input'))
                if (e.shape!=(z,) or e.dtype!=torch.bool or s.shape!=(z,n) or s.dtype!=torch.bool
                    or x.shape!=(z,64) or u.shape!=(64,) or not bool(torch.isfinite(x).all() and torch.isfinite(u).all())
                    or bool(s[~e].any()) or bool(x[~e].count_nonzero())):
                    raise ValueError('Invalid physical evidence or unobserved spike')
            mask=torch.stack([f['exposed'] for f in frames]);spikes=torch.stack([f['spikes'] for f in frames])
            count=mask.sum(0)
            aff.append(frames[0]['router_input'].float())
            rates.append(spikes.float().sum(0)/count.clamp_min(1)[:,None])
            exposed.append(count>0);features.append(read[offset]);offset+=1
        traces.append({'record_key':r.key,'afferents':torch.stack(aff),'native_read':torch.stack(features),
                       'native_rates':torch.stack(rates),'exposed':torch.stack(exposed)})
    if offset!=len(batch.case_ids):raise ValueError('Unexpected extra captured positions')
    if export_native_bundle(core)['export_sha256']!=original['export_sha256']:
        raise RuntimeError('Native calibration source changed')
    payload={'runtime_sha256':original['original']['runtime_sha256'],'corpus_records_sha256':corpus.manifest['records_sha256'],
             'traces':traces,'physical_capture_sha256':zone['sha256'],
             'reduction':'first physical router input; per-zone mean over exposed dwell ticks only',
             'native_read_source':'captured_post_role_native_decoder_input.v1',
             'max_abs_reconstructed_input_difference':float(error),
             'capture_protocol_sha256':None if receipt.get('capture_protocol') is None else data_sha256(receipt['capture_protocol']),
             'native_tick_parity_claimed':False}
    payload['calibration_sha256']=data_sha256(payload)
    return payload
