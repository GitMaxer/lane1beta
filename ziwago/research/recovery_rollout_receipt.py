"""Separate opt-in native recovery receipt validator; stock strict runner unchanged.
The stock verifier explicitly disallows recovery. This research-only verifier
retains its native raw/surface/clock checks and independently binds actual
extra windows to observed physical dwell receipts, with no ledger rewriting.
"""
from ziwago.evaluation.native_generation_probe import _same_receipt
from ziwago.organism.trainer_handoff import data_sha256

def _recovery_receipt(result,extra,dwell_rows,receipts):
    if type(extra) is not int or not 0<=extra<=16 or len(dwell_rows)!=len(receipts):return False
    r=result.get("mesh_recovery",{});used=ticks=0
    for d,rec in zip(dwell_rows,receipts):
        w=d.get("recovery_extra_windows_used",0);windows=d.get("recovery_windows",[]);t=sum(v["actual_ticks"] for v in windows[1:]) if windows else 0
        if windows and (len(windows)!=w+1 or sum(v["actual_ticks"] for v in windows)!=rec["tick_after"]-rec["tick_before"]):return False
        if type(w) is not int or type(t) is not int or not 0<=w<=extra or not 0<=t<=rec["tick_after"]-rec["tick_before"]:return False
        used+=w;ticks+=t
    return (r.get("enabled") is (extra>0) and r.get("executed") is (used>0)
            and _same_receipt(r.get("extra_windows_per_silent_token_cap"),extra)
            and _same_receipt(r.get("extra_windows_used"),used)
            and _same_receipt(r.get("extra_ticks_used"),ticks))

def validate_recovery_rollout(core, case, result, receipts, *, start_tick, end_tick, max_tokens, extra_windows, dwell_rows):
    """Verify returned trajectory against independently observed raw calls.

    Standalone score_raw_generation remains a legacy unbound report scorer;
    production diagnostic entry points must pass here before awarding credit.
    """
    if not isinstance(result,dict):
        raise ValueError('Missing returned native generation mapping')
    trace=result.get('token_evidence_trace')
    limit=min(max_tokens,core.dendritic_plateau_readout.max_pos)
    if (not isinstance(trace,list) or not receipts or len(trace)!=len(receipts)
            or len(receipts)>limit or result.get('stimulus')!=case.prompt
            or data_sha256(list(core.spiking_language_loop.token_ids))!=receipts[0]['vocabulary_sha256']
            or not _same_receipt(core.eos_token_id,receipts[0]['raw_eos']['eos_token_id'])
            or not _same_receipt(result.get('episode_chain_segments_generated'),1)
            or not _same_receipt(result.get('episode_chain_sentences_generated'),1)
            or result.get('legacy_ngram_request',{}).get('requested') is not False
            or not _recovery_receipt(result,extra_windows,dwell_rows,receipts)
            or result.get('cortical_fast_adaptation_release',{}).get('applied') is not False):
        raise ValueError('Returned recovery rollout does not match the observed research policy')
    selected=[];surface=[];previous_tick=start_tick;distribution_ticks=0
    terminal=None
    for i,(row,rec) in enumerate(zip(trace,receipts)):
        if not isinstance(row,dict) or terminal is not None:
            raise ValueError('Duplicate or post-terminal native distribution')
        if rec['tick_before']<previous_tick or rec['tick_after']>end_tick:
            raise ValueError('Returned distribution clock lies outside actual rollout')
        previous_tick=rec['tick_after']
        distribution_ticks+=rec['tick_after']-rec['tick_before']
        ledger_frames=row.get('mesh_event_frames')
        if not isinstance(ledger_frames,list) or any(not isinstance(f,dict) for f in ledger_frames):
            raise ValueError('Missing returned physical frame ledger')
        expected={
            'position':i,'prefix':selected,'mesh_event_available':rec['eventful'],
            'decision_status':rec['status'],'candidate_count':rec['vocabulary'],
            'learned_vocabulary_count':rec['vocabulary'],'argmax_token_id':rec['argmax'],
            'raw_eos':rec['raw_eos'],
        }
        if (rec['position']!=i or not _same_receipt(rec['prefix'],selected)
                or not _same_receipt({key:row.get(key) for key in expected},expected)
                or not _same_receipt([f.get('tick_id') for f in ledger_frames],rec['frame_ticks'])):
            raise ValueError('Returned native ledger disagrees with independent observation')
        if rec['eventful']:
            token=rec['argmax']
            new_surface=[] if token==core.eos_token_id else [token]
            expected_decision=dict(status='selected_by_search',selected_token_id=token,
                                   branch_token_ids=selected+[token],surface_token_ids=new_surface,
                                   committed=True)
            selected.append(token);surface.extend(new_surface)
            if token==core.eos_token_id:terminal='learned_eos'
        else:
            expected_decision=dict(status='no_mesh_event',selected_token_id=None,
                                   branch_token_ids=list(selected),surface_token_ids=[],committed=False)
            terminal='no_mesh_event'
        if not _same_receipt(row.get('decision'),expected_decision):
            raise ValueError('Returned selected decision or surface branch disagrees with raw argmax')
    if terminal is None:
        if len(receipts)!=limit:
            raise ValueError('Rollout ended before the actual bounded token budget')
        terminal='token_budget'
    if (not _same_receipt(result.get('selected_decoder_decision_token_ids'),selected)
            or not _same_receipt(result.get('selected_surface_token_ids'),surface)
            or not _same_receipt(result.get('generated_tokens_count'),len(surface))
            or result.get('generation_finish_reason')!=terminal
            or not _same_receipt(result.get('segment_finish_reasons'),[terminal])
            or result.get('stopped_by_learned_eos') is not (terminal=='learned_eos')
            or result.get('eos_selected') is not (terminal=='learned_eos')):
        raise ValueError('Returned surface, decision list or terminal reason disagrees with observation')
    # Production Flat decodes the complete raw-token sequence before stripping,
    # including UTF-8 bytes split across multiple tokens. Never score supplied
    # surface text until this exact native decoding agrees byte for byte.
    decoded=core.decode_tokens(surface).strip()
    if not isinstance(decoded,str) or result.get('pure_weight_generated_response')!=decoded:
        raise ValueError('Returned response text differs from native decoded surface token IDs')
    elapsed=end_tick-start_tick
    if distribution_ticks>elapsed:
        raise ValueError('Distribution physical tick accounting exceeds actual rollout')
    return dict(observed_receipt_sha256=data_sha256(receipts),
                observed_vocab_order_sha256=receipts[0]['vocabulary_sha256'],
                observed_distribution_ticks=distribution_ticks,
                observed_prefill_ticks=receipts[0]['tick_before']-start_tick,
                observed_post_distribution_ticks=end_tick-receipts[-1]['tick_after'],
                observed_between_distribution_ticks=elapsed-distribution_ticks-
                    (receipts[0]['tick_before']-start_tick)-(end_tick-receipts[-1]['tick_after']),
                native_surface_verified=True)
