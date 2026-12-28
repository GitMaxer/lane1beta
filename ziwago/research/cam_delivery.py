"""Physical event delivery and production-prefix scoring, evaluation only.

Fresh zonal winners, raw proposals and recurrence are distinct. A nonzero
recurrent pattern without a final zonal source is not a decoder event.
No reference token enters a native forward or branch-selection call.
"""
from __future__ import annotations

import copy
import math
import torch

from ziwago.organism.trainer_handoff import data_sha256


def _count(mask):
    return int(torch.count_nonzero(mask).item())


def capture_distribution_delivery(core, frames, out, eventful):
    """Independently account actual source-tagged frame tensors, not summaries."""
    rows = []
    nz = len(core.moe_cortex.columns)
    for frame in frames:
        spikes, raw, final, activity = (getattr(frame, key, None) for key in
            ('spikes_by_zone', 'mesh_winner_zones', 'mesh_final_source', 'mesh_activity'))
        if (not all(isinstance(t, torch.Tensor) for t in (spikes, raw, final, activity))
                or spikes.ndim != 3 or spikes.shape[0] != nz or raw.shape != spikes.shape[1:]
                or final.shape != raw.shape or activity.shape != raw.shape
                or raw.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or final.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or not bool(torch.isfinite(spikes).all() and torch.isfinite(activity).all())
                or bool((spikes < 0).any() or (activity < 0).any())
                or bool(((raw < -1)|(raw >= nz)).any() or ((final < -2)|(final >= nz)).any())):
            raise ValueError('Malformed actual physical source frame')
        fresh, rec, silent, proposal = final >= 0, final == -2, final == -1, raw >= 0
        if bool(((fresh & (raw != final)) | (silent & proposal) | ((activity > 0) != ~silent)).any()):
            raise ValueError('Physical source conservation failure')
        active = tuple(frame.active_zone_ids)
        if len(set(active)) != len(active) or any(type(z) is not int or not 0 <= z < nz for z in active):
            raise ValueError('Invalid native active zone IDs')
        mask = torch.zeros(nz, dtype=torch.bool, device=spikes.device)
        mask[list(active)] = True
        if bool((spikes[~mask] != 0).any()) or bool((~mask.to(raw.device)[raw[proposal].long()]).any()):
            raise ValueError('Unexposed zone produced source evidence')
        zcount, pcount, ncount = _count(spikes != 0), _count(proposal), _count(fresh)
        rows.append(dict(tick_id=frame.tick_id,active_zones=list(active),source_spikes=zcount,
                         raw_proposals=pcount,final_fresh=ncount,final_recurrent=_count(rec),
                         recurrent_over_raw=_count(rec & proposal),final_silent=_count(silent),
                         destination_cells=final.numel()))
    if not rows:
        raise ValueError('No physical delivery frames')
    keys=('source_spikes','raw_proposals','final_fresh','final_recurrent','recurrent_over_raw','final_silent','destination_cells')
    totals={key:sum(r[key] for r in rows) for key in keys}
    loop=core.spiking_language_loop
    if (totals['final_fresh'] + totals['final_recurrent'] + totals['final_silent'] != totals['destination_cells']
            or totals['final_fresh'] + totals['recurrent_over_raw'] != totals['raw_proposals']
            or bool(totals['final_fresh']) is not eventful
            or totals['final_fresh'] != loop.last_mesh_winner_count
            or totals['source_spikes'] != loop.last_zonal_spike_count):
        raise ValueError('Native event flag or physical source counts contradict frames')
    if eventful:
        stage='fresh_delivery'
    elif totals['source_spikes']==0:
        stage='no_cortical_spikes'
    elif totals['raw_proposals']==0:
        stage='no_raw_mesh_proposal'
    else:
        stage='recurrent_competition_without_fresh_winner'
    first=next((r['tick_id'] for r in rows if r['final_fresh']),None)
    return {'eventful':eventful,'first_fresh_tick':first,'stage':stage,'frames':rows,'totals':totals,
            'dwell':copy.deepcopy(getattr(out,'dwell_telemetry',{}) or {})}


def _window_counts(delivery, cap):
    frames, dwell = delivery['frames'], delivery['dwell']
    if not cap:
        if dwell.get('recovery_extra_windows_used',0) != 0 or dwell.get('recovery_windows'):
            raise ValueError('Unexpected recovery in zero-cap policy')
        return 0, 0
    windows = dwell.get('recovery_windows')
    if not isinstance(windows,list) or not 1 <= len(windows) <= cap+1:
        raise ValueError('Missing or over-budget recovery windows')
    offset=0; first_ticks=None
    for i,w in enumerate(windows):
        if not isinstance(w,dict) or set(w)!={'window','actual_ticks','final_zonal_event'}:
            raise ValueError('Invalid recovery window receipt')
        n=w['actual_ticks']
        if type(w['window']) is not int or w['window']!=i or type(n) is not int or n<1 or offset+n>len(frames):
            raise ValueError('Recovery window contradicts physical frame count')
        event=any(f['final_fresh']>0 for f in frames[offset:offset+n])
        if w['final_zonal_event'] is not event or (event and i+1<len(windows)):
            raise ValueError('Recovery continued after actual fresh event or misreported event')
        if i==0:first_ticks=n
        offset+=n
    if (offset!=len(frames) or type(dwell.get('recovery_extra_windows_used')) is not int
            or type(dwell.get('recovery_total_ticks')) is not int
            or dwell['recovery_extra_windows_used']!=len(windows)-1 or dwell['recovery_total_ticks']!=offset):
        raise ValueError('Recovery timing accounting contradicts actual physical frames')
    return len(windows)-1, offset-first_ticks


def validate_rollout_recovery(result, receipts, cap, *, post_token=None):
    """Bind every claimed recovery cost and event to observed frame sequence."""
    windows=ticks=0
    for ledger,r in zip(result['token_evidence_trace'],receipts,strict=True):
        delivery=r['delivery']
        if data_sha256(ledger.get('adaptive_dwell',{}))!=data_sha256(delivery['dwell']):
            raise ValueError('Returned recovery ledger differs from physical distribution')
        applied_cap=cap
        if post_token is not None:
            from ziwago.research.cam_post_token_recovery import next_cap
            applied_cap=next_cap(post_token,cap,r["prefix"],windows)
        nw,nt=_window_counts(delivery,applied_cap)
        windows+=nw;ticks+=nt
    expected={'enabled':bool(cap),'executed':bool(windows),'extra_windows_per_silent_token_cap':cap,
              'extra_windows_used':windows,'extra_ticks_used':ticks}
    if post_token is not None:
        expected.update(extra_windows_per_silent_token_cap=max(cap,post_token.post_cap),policy="post_token_budgeted",
                        first_position_cap=cap,post_token_cap=post_token.post_cap,total_extra_window_cap=post_token.total_cap)
    if data_sha256(result.get('mesh_recovery'))!=data_sha256(expected):
        raise ValueError('Returned recovery totals disagree with physical distribution')


def score_reference_on_free_prefix(core, canonical, receipts):
    """Score only observed native free distributions on the canonical prefix.

    The first accepted string is the declared canonical reference, not a
    winner-picked alternative. Diverged or unreached positions stay missing.
    EOS is independent and scored only if actually reached on canonical prefix.
    """
    target_ids=list(core.encode_text(canonical))
    eos=core.eos_token_id
    if (not target_ids or eos in target_ids
            or len(target_ids)+1>core.dendritic_plateau_readout.max_pos):
        return {'available':False,'reason':'canonical reference empty, has EOS, or exceeds position budget'}
    targets=target_ids+[eos]
    seen={r['position']:r for r in receipts}
    rows=[]
    for i,target in enumerate(targets):
        row=dict(position=i,target_id=int(target),is_eos=i==len(target_ids),status='not_reached',rank=None,nll=None)
        r=seen.get(i)
        if r is not None:
            if r['prefix']!=target_ids[:i]:row['status']='prefix_diverged'
            elif not r['eventful']:row['status']='eventless'
            elif target not in r['decoder_tokens']:row['status']='target_outside_registered_vocabulary'
            else:
                x=r['raw_logits'].double();col=r['decoder_tokens'].index(target)
                shifted=x-x.max();nll=float(torch.logsumexp(shifted,0)-shifted[col])
                if not math.isfinite(nll):raise ValueError('Nonfinite free prefix target likelihood')
                row.update(status='scored',rank=1+int(((x>x[col])|((x==x[col])&(torch.arange(len(x))<col))).sum()),nll=nll)
        rows.append(row)
    scores=[r['nll'] for r in rows if r['status']=='scored']
    return {'available':True,'canonical_token_ids':target_ids,'positions':rows,'scored_positions':len(scores),
            'declared_positions':len(rows),'mean_nll_scored_only':sum(scores)/len(scores) if scores else None,
            'reference_prefix_forced':False}


from contextlib import contextmanager
from functools import wraps


@contextmanager
def observe_fast_release(core):
    """Independently verify the only intended threshold intervention, in place."""
    owner=core.moe_cortex; name='release_fast_spike_adaptation'; original=getattr(owner,name)
    had=name in vars(owner); prior=vars(owner).get(name); receipts=[]
    @wraps(original)
    def observed(*args,**kwargs):
        pools=[c.pyr for c in owner.columns if isinstance(getattr(c.pyr,'theta',None),torch.Tensor)
               and isinstance(getattr(c.pyr,'theta_base',None),torch.Tensor)]
        if not pools:raise ValueError('Missing actual fast adaptation owners')
        base=[p.theta_base.detach().clone() for p in pools]
        offsets=[(p.theta.detach().float()-p.theta_base.detach().float()).reshape(-1) for p in pools]
        report=original(*args,**kwargs)
        if any(data_sha256(p.theta_base)!=data_sha256(b) or data_sha256(p.theta)!=data_sha256(b)
               for p,b in zip(pools,base,strict=True)):
            raise ValueError('Fast adaptation release did not preserve the slow baseline exactly')
        all_offsets=torch.cat(offsets)
        receipts.append(dict(pool_count=len(pools),neuron_count=all_offsets.numel(),
                             nonzero_offsets=_count(all_offsets!=0),
                             base_preserved=True,fast_threshold_rebased=True,reported=copy.deepcopy(report)))
        return report
    setattr(owner,name,observed)
    try:yield receipts
    finally:
        if had:setattr(owner,name,prior)
        else:delattr(owner,name)


def validate_fast_release(result, observed, requested):
    if len(observed)!=int(requested):raise ValueError('Unexpected number of actual fast adaptation releases')
    if requested:
        got=observed[0];reported=got['reported']
        if (data_sha256(reported)!=data_sha256(result.get('cortical_fast_adaptation_release'))
                or reported.get('applied') is not True or reported.get('neuron_pools')!=got['pool_count']
                or reported.get('neurons')!=got['neuron_count'] or reported.get('neurons_with_fast_offset')!=got['nonzero_offsets']):
            raise ValueError('Returned fast adaptation release differs from actual threshold owners')
