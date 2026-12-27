"""Opt-in strict assembly of observed native teacher-prefix alternatives.

No new capture or generation protocol. Caller supplies independently measured,
same-anchor complete alternative branches from capture_native_replay_cases,
including full physical zone evidence and structural destination support.
This validates identities/observations, not their independent provenance or
production free-generation equivalence. Does not fit/install a candidate.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.trace_anchor import preflight_trace_anchor, _assert_current
from ziwago.organism.native_replay_capture import NativeReplayCase
from ziwago.cortex.trace_frozen_replay import _payload, _prepare


_PROTOCOL = {
    'id':'native_teacher_forced_likelihood.v1',
    'release_fast_adaptation':False,
    'prefix_commit_protocol':'reference_prefix_no_production_branch_commit',
    'fo_phrase_boundary_feedback':False,
    'son_reset_and_observe':False,
    'production_route_parity_verified':False,
}


@dataclass(frozen=True)
class PreparedNativeLegalSequence:
    read: torch.Tensor
    objective_kwargs: dict
    receipt: dict

    def loss(self,weight,*,chunk=4096):
        """Use only the exact prepared evidence; weight remains external."""
        from ziwago.cognition.language.legal_sequence_objective import legal_sequence_nll
        if (self.receipt.get('status')!='NATIVE_TEACHER_PREFIX_ASSEMBLED_NOT_ACCEPTED'
                or self.receipt.get('release_permitted') is not False
                or self.receipt.get('assembly_sha256')!=data_sha256({k:v for k,v in self.receipt.items() if k!='assembly_sha256'})
                or self.receipt.get('native_read_sha256')!=data_sha256(self.read)
                or self.receipt.get('objective_sha256')!=data_sha256(self.objective_kwargs)):
            raise ValueError("Prepared native legal evidence changed")
        return legal_sequence_nll(self.read,weight,chunk=chunk,**self.objective_kwargs)


@torch.no_grad()
def assemble_native_legal_sequence(core,batch,cases,capture_receipt,*,anchor_path,anchor_receipt,
                                   max_zone_cells=8388608):
    """Build one immutable post-axis row per *exactly matching* shared prefix.

    One prompt/family; all alternatives captured separately and explicitly
    accepted; all positions genuine event-bearing including EOS. Every
    shared prefix must match all retained feature and physical evidence bytes.
    A content hash pins evidence, not proof of independent capture.
    """
    cases=tuple(cases)
    if (not 1<=len(cases)<=128 or any(type(c) is not NativeReplayCase for c in cases)
            or any(not isinstance(v,str) or not v.strip() for c in cases for v in (c.case_id,c.family_id,c.prompt,c.response))
            or len({c.case_id for c in cases})!=len(cases)
            or len({c.prompt for c in cases})!=1 or len({c.family_id for c in cases})!=1
            or any(not isinstance(c.acceptable_responses,tuple) or not c.acceptable_responses
                   or len(c.acceptable_responses)>128
                   or any(not isinstance(a,str) or not a.strip() for a in c.acceptable_responses)
                   for c in cases)):
        raise ValueError("Explicit complete alternative cases for one prompt and family required")
    if (not isinstance(capture_receipt,dict) or capture_receipt.get('status')!='CAPTURED_NOT_ACCEPTED'
            or capture_receipt.get('anchor')!=anchor_receipt.get('anchor')
            or capture_receipt.get('source_restored') is not True
            or capture_receipt.get('no_live_learning') is not True
            or capture_receipt.get('assimilation_claimed') is not False
            or capture_receipt.get('capture_protocol')!=_PROTOCOL
            or capture_receipt.get('structural_destination_support_checked') is not True
            or capture_receipt.get('cases_sha256')!=data_sha256([vars(c) for c in cases])
            or capture_receipt.get('batch_sha256')!=data_sha256(_payload(batch))
            or capture_receipt.get('case_count')!=len(cases)
            or capture_receipt.get('positions')!=len(batch.case_ids)
            or not 1<=len(batch.case_ids)<=8192):
        raise ValueError("Exact native legal capture identity and structural protocol required")
    zone=capture_receipt.get('zone_capture',{})
    if (type(max_zone_cells) is not int or max_zone_cells<1 or not isinstance(zone,dict)
            or type(zone.get('zone_cells')) is not int or not 1<=zone['zone_cells']<=max_zone_cells):
        raise ValueError("Bounded complete physical zone evidence required")
    zone_rows=zone.get('evidence')
    if (not isinstance(zone_rows,list) or len(zone_rows)!=len(batch.case_ids)
            or any(not isinstance(r,dict) for r in zone_rows)
            or [r.get('position_id') for r in zone_rows]!=list(batch.case_ids)
            or data_sha256(zone_rows)!=zone.get('sha256')):
        raise ValueError("Complete physical zone evidence required")
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED' or proof.get('anchor')!=capture_receipt['anchor']:
        raise ValueError("Exact native legal anchor required")
    try:
        # Encode on a protected context: BPE cache is serialized native state.
        with core.evaluation_context():
            encoded=[(tuple(core.encode_text(c.response)),tuple(tuple(core.encode_text(a)) for a in c.acceptable_responses)) for c in cases]
    finally:
        _assert_current(core,anchor_receipt)
    try:
        loop=core.spiking_language_loop;mapping=loop.token_to_col;eos=core.eos_token_id
        answers=tuple(x for x,_ in encoded)
        def valid(seq):
            return 0<len(seq)<=512 and eos not in seq and all(type(t) is int and t in mapping for t in seq)
        if (eos not in mapping or len(set(answers))!=len(answers)
                or any(not valid(a) for a in answers)
                or any(len(set(alts))!=len(alts) or set(alts)!=set(answers) or any(not valid(a) for a in alts)
                       for _,alts in encoded)):
            raise ValueError("Every distinct registered complete alternative must be observed")
        with torch.autocast(device_type=loop.w_projector.device.type,enabled=False):
            _reconstructed,y,event,_,_=_prepare(batch,loop,loop.w_projector.device)
        if not bool(event.all()) or capture_receipt.get('eventful_positions')!=len(batch.case_ids):
            raise ValueError("Every legal prefix requires a genuine eventful decision, including EOS")
        with torch.autocast(device_type=loop.w_projector.device.type,enabled=False):
            read=loop.decoder_input(batch.captured_post_role.detach().to(loop.w_projector.device)).detach().to(loop.w_projector)
        if not bool(torch.isfinite(read).all()):
            raise ValueError("Nonfinite actual legal capture read")
        cases_r=capture_receipt.get('case_receipts')
        if not isinstance(cases_r,list) or len(cases_r)!=len(cases):
            raise ValueError("Missing complete native case receipts")
        prefix_rows={};prefix_digests={};offset=0;total_ticks=0
        base_tick=proof['anchor']['physical_tick']
        z,n=proof['anchor']['topology']
        zone_cells=0
        for c,answer,cr in zip(cases,answers,cases_r):
            if (not isinstance(cr,dict) or cr.get('case_id')!=c.case_id
                    or cr.get('response_positions')!=len(answer)+1 or cr.get('eventful')!=len(answer)+1
                    or type(cr.get('physical_ticks')) is not int or cr['physical_ticks']<=0
                    or not isinstance(cr.get('content'),list) or len(cr['content'])!=len(answer)
                    or not isinstance(cr.get('termination'),dict)):
                raise ValueError("Invalid complete native alternative receipt")
            all_ticks=[]
            for pos,target in enumerate(answer+(eos,)):
                if (offset>=len(batch.case_ids) or batch.case_ids[offset]!=f'{c.case_id}:{pos}'
                        or batch.family_ids[offset]!=c.family_id or int(batch.targets[offset])!=target
                        or int(y[offset])!=mapping[target]):
                    raise ValueError("Native legal target/position mismatch")
                score=cr['content'][pos] if pos<len(answer) else cr['termination']
                target_key='gold_token_id' if pos<len(answer) else 'target_token'
                ticks=batch.tick_ids[offset][batch.tick_ids[offset]>=0].tolist()
                if (not isinstance(score,dict) or score.get(target_key)!=target or score.get('mesh_event_available',score.get('decision_available')) is not True
                        or tuple(score.get('physical_tick_ids',()))!=tuple(ticks)):
                    raise ValueError("Native legal decision receipt mismatch")
                frames=zone_rows[offset].get('frames')
                if (not isinstance(frames,(tuple,list)) or any(not isinstance(f,dict) for f in frames)
                        or [f.get('tick_id') for f in frames]!=ticks):
                    raise ValueError("Native legal zone tick mismatch")
                for f in frames:
                    e,s,a,r=(f.get(k) for k in ('exposed','spikes','zone_afferents','router_input'))
                    if (not all(torch.is_tensor(v) for v in (e,s,a,r)) or e.dtype!=torch.bool or s.dtype!=torch.bool
                            or e.shape!=(z,) or s.shape!=(z,n) or a.shape!=(z,64) or r.shape!=(64,)
                            or not a.is_floating_point() or not r.is_floating_point()
                            or not isinstance(f.get('phase'),str) or not bool(torch.isfinite(a).all() and torch.isfinite(r).all())
                            or e.device!=s.device or e.device!=a.device or bool(s[~e].any()) or bool(a[~e].count_nonzero())):
                        raise ValueError("Invalid physical zone observation")
                    zone_cells+=s.numel()
                    if zone_cells>max_zone_cells:
                        raise ValueError("Physical zone evidence exceeds assembly budget")
                all_ticks.extend(ticks)
                prefix=tuple(mapping[t] for t in answer[:pos])
                evidence={'pre_role':batch.pre_role[offset],'captured_post_role':batch.captured_post_role[offset],
                          'native_read':read[offset],'mesh_bins':batch.role.mesh_bins[offset],
                          'role_trace':None if batch.role.role_trace is None else batch.role.role_trace[offset],
                          'role_present':None if batch.role.role_present is None else batch.role.role_present[offset],
                          'ticks':batch.tick_ids[offset],'winning':batch.winning[offset],
                          'grounded':batch.grounded[offset],'eventful':batch.role.eventful[offset],
                          'zones':frames}
                digest=data_sha256(evidence)
                if prefix in prefix_digests and prefix_digests[prefix]!=digest:
                    raise ValueError("Conflicting independently captured shared-prefix evidence")
                prefix_digests[prefix]=digest;prefix_rows.setdefault(prefix,offset)
                offset+=1
            if (not all_ticks or all_ticks[0]<=base_tick or all_ticks[-1]!=base_tick+cr['physical_ticks']
                    or all_ticks!=list(range(all_ticks[0],all_ticks[-1]+1))):
                raise ValueError("Native legal alternative physical chronology mismatch")
            total_ticks+=cr['physical_ticks']
        if (offset!=len(batch.case_ids) or total_ticks!=capture_receipt.get('physical_ticks_including_prefill')
                or zone_cells!=zone.get('zone_cells') or len(prefix_rows)>4096):
            raise ValueError("Unexpected extra or incomplete legal native evidence")
        prefixes=tuple(prefix_rows)
        indexes=[prefix_rows[p] for p in prefixes]
        assembled=read[indexes].clone()
        kwargs={'prefixes':prefixes,'answers':tuple(tuple(mapping[t] for t in a) for a in answers),
                'eos_column':mapping[eos],'eventful':torch.ones(len(prefixes),dtype=torch.bool,device=read.device),
                'anchor_sha256':proof['anchor']['runtime_sha256'],'protocol_sha256':data_sha256(_PROTOCOL),
                'declared_complete':True}
        receipt={'status':'NATIVE_TEACHER_PREFIX_ASSEMBLED_NOT_ACCEPTED','anchor':proof['anchor'],
                 'capture_protocol_sha256':kwargs['protocol_sha256'],'source_cases_sha256':capture_receipt['cases_sha256'],
                 'source_batch_sha256':capture_receipt['batch_sha256'],'zone_capture_sha256':zone['sha256'],
                 'prefix_evidence_sha256':[prefix_digests[p] for p in prefixes],
                 'prefixes_sha256':data_sha256(prefixes),'answers_sha256':data_sha256(kwargs['answers']),
                 'native_read_sha256':data_sha256(assembled),'objective_sha256':data_sha256(kwargs),'positions_before_dedup':offset,
                 'unique_prefixes':len(prefixes),'source_restored':True,'native_free_parity_verified':False,
                 'release_permitted':False}
        receipt['assembly_sha256']=data_sha256(receipt)
        return PreparedNativeLegalSequence(assembled,kwargs,receipt)
    finally:
        _assert_current(core,anchor_receipt)
