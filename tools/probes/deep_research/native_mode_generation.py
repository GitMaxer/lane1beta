"""Research-only opt-in mode evaluator with existing native physical receipt guard."""
from dataclasses import asdict
import time
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import (
    _validate_cases,_native_clock,_observe_raw_eos,_validate_observed_rollout,score_raw_generation)

def physical_observation(rec,recovery_windows):
    keys=("tick_before","tick_after","frame_ticks")
    if recovery_windows:keys+=("physical_frame_ticks","recovery_windows")
    return {key:rec[key] for key in keys}

def evaluate_mode(core,cases,mode,*,cache,max_tokens=4,max_seconds=180,max_ticks=3500,recovery_windows=1,release_adaptation=True):
    if mode not in ("native","consistent","phase"):raise ValueError("unapproved mode")
    if type(recovery_windows) is not int or not 0<=recovery_windows<=16 or type(release_adaptation) is not bool:raise ValueError("invalid native recovery policy")
    cases=_validate_cases(cases)
    if any(any(m in c.prompt.lower() for m in ("in detail","elaborate","full paragraph","two sentences")) for c in cases):
        raise ValueError("single-segment inventory required")
    t0=time.monotonic();used=0;rows=[]
    for case in cases:
        if time.monotonic()-t0>=max_seconds:raise TimeoutError("no partial report")
        tick=_native_clock(core)
        with core.evaluation_context(external_backup_cache=cache):
            with _observe_raw_eos(core,strict=True,recovery_cap=recovery_windows) as receipts:
                generated=core.pure_neural_generate_response(case.prompt,max_tokens=max_tokens,use_ngrams=False,
                   beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery_windows,release_adaptation=release_adaptation,
                   query_preparation_mode=mode)
            end=_native_clock(core)
            if generated.get("query_preparation_mode")!=mode:raise RuntimeError("native mode not honored")
            verified=_validate_observed_rollout(core,case,generated,receipts,start_tick=tick,end_tick=end,
                         max_tokens=max_tokens,recovery_cap=recovery_windows,release_adaptation=release_adaptation)
            row=score_raw_generation(case,generated,eos_token_id=core.eos_token_id,physical_ticks=end-tick,
                         max_tokens=max_tokens,expected_vocab_count=len(core.spiking_language_loop.token_ids))
            row.update(verified,query_mode=mode,declared_recovery=dict(generated["mesh_recovery"]),declared_release_adaptation=release_adaptation)
            for record,rec in zip(row["raw_decisions"],receipts,strict=True):
                record["physical_observation"]=physical_observation(rec,recovery_windows)
        if _native_clock(core)!=tick:raise RuntimeError("clock rollback failed")
        used+=end-tick
        if used>max_ticks or time.monotonic()-t0>=max_seconds:raise TimeoutError("no partial report")
        rows.append(row)
    return dict(case_count=len(rows),cases_sha256=data_sha256([asdict(c) for c in cases]),rows=rows,physical_ticks=used,
       **{k:sum(int(r[k]) for r in rows) for k in ("empty","immediate_eos","learned_eos","content_exact","completed_correct")},
       query_mode=mode,observed_rollout_receipts_verified=True,release_permitted=False)
