"""Wave67 exact-anchor compartment/readout sensitivity and native delay."""
from tools.probes.causal_context_atlas import _require
from tools.probes.read_first_consolidation import _branch,_retention_wait,retention_delta
from ziwago.organism.readout_coupling import compare_readouts,first_fault
from ziwago.organism.decoder_margin import compare_drives,compare_margins
from ziwago.scco.replay_mass import MASS_TOL

ENDPOINTS=(1,6)
DELAY_TICKS=512
DELAY_REPLAY_INTERVAL_MS=1_000_000_000
INTERVENTIONS={"intact_repeat":"intact","all_slow_undo":"all_slow","all_fast_undo":"all_fast",
               "paired_slow_undo":"paired_slow","paired_fast_undo":"paired_fast","paired_both_undo":"paired_both"}


def diagnose_compartments(core,journal,intact,*,observe,endpoint,applied_mass,check_time):
    from ziwago.organism.native_slot_bundle import export_native_bundle
    _require(core.chemistry.is_awake and journal.core is core and not journal.active,
             "Wave67 requires an awake owner-bound endpoint")
    certificate=journal.endpoint()
    _require(abs(certificate["actual_native_l1"]-applied_mass)<=MASS_TOL,
             "Unmatched native replay journal")
    anchor=export_native_bundle(core)["export_sha256"]
    tick=int(core.chemistry.tick)
    variants={}
    for arm,mode in INTERVENTIONS.items():
        check_time()
        with _branch(core) as start:
            _require(start==anchor and int(core.chemistry.tick)==tick,"Unmatched Wave67 state")
            with journal.intervene_compartments(mode) as edit:
                panel=observe(drive_journal=journal)
            _require(int(core.chemistry.tick)==tick,"Speculative readout advanced physical clock")
        _require(export_native_bundle(core)["export_sha256"]==anchor,"Wave67 failed rollback")
        variants[arm]={"intervention":edit,"panel":panel,
            "readout_comparison":compare_readouts(intact,panel,core.eos_token_id),
            "drive_comparison":compare_drives(intact,panel),"margin_comparison":compare_margins(intact,panel)}
    repeat=variants["intact_repeat"]["panel"]
    matched=repeat==intact
    for v in variants.values():
        if not v["intervention"]["contacts"]:
            _require(v["panel"]==repeat,"Null Wave67 intervention altered response")
    paired=[variants[k]["intervention"] for k in ("paired_slow_undo","paired_fast_undo","paired_both_undo")]
    _require(all([(r["column_id"],r["indices_sha256"]) for r in p["columns"]]
                 ==[(r["column_id"],r["indices_sha256"]) for r in paired[0]["columns"]] for p in paired),
             "Unmatched compartment comparison support")
    _require(journal.endpoint()==certificate and not journal.active,"Readout altered journal")
    return {"endpoint":endpoint,"start_sha256":anchor,"physical_tick":tick,"journal":certificate,
            "intact_repeat_matched":matched,"source_restored":True,"release_permitted":False,
            "status":"PAIRED_NATIVE_DIAGNOSTIC_ONLY" if matched else "INCONCLUSIVE_UNMATCHED_REPEAT",
            "intact_faults":{k:first_fault(v,core.eos_token_id) for k,v in intact.items()},
            "variants":variants}


def reservoir_snapshot(core,journal=None):
    """Actual current FF masses; not a fit to a hypothetical decay curve."""
    import torch
    from ziwago.organism.trainer_handoff import data_sha256
    rows=[]
    with torch.no_grad():
        for cid,c in enumerate(core.moe_cortex.columns):
            syn=c.w_ff
            mask=syn.mask
            row={"column_id":cid,"structural_contacts":int(mask.sum()),
                "slow_l1":float(syn.w_slow[mask].double().abs().sum()),
                "fast_l1":float(syn.w_fast[mask].double().abs().sum()),
                "slow_sha256":data_sha256(syn.w_slow),"fast_sha256":data_sha256(syn.w_fast)}
            if journal is not None and cid in journal.columns:
                touched=journal.columns[cid]["seen"]
                row.update({"journal_contacts":int(touched.sum()),
                    "touched_slow_l1":float(syn.w_slow[touched].double().abs().sum()),
                    "touched_fast_l1":float(syn.w_fast[touched].double().abs().sum())})
            rows.append(row)
    return {"tick":int(core.chemistry.tick),"by_column":rows,
            "slow_l1":sum(r["slow_l1"] for r in rows),"fast_l1":sum(r["fast_l1"] for r in rows),
            "touched_slow_l1":sum(r.get("touched_slow_l1",0.) for r in rows) if journal is not None else None,
            "touched_fast_l1":sum(r.get("touched_fast_l1",0.) for r in rows) if journal is not None else None}


def delayed_readout(core,*,journal,intact,observe,applied_mass,check_time):
    """Longer native zero-input hold, with only further replay admission paused.

    No artificial fast clearing, clock skip, imposed sleep or loss-conditioned
    stopping. Natural phase changes are retained and invalidate the strict
    awake-control comparison if they occur.
    """
    from ziwago.scco.fresh_replay import current_fresh_replay
    _require(current_fresh_replay(core) is None and core.chemistry.is_awake,
             "Wave67 delay requires awake endpoint outside custom replay scope")
    before=reservoir_snapshot(core,journal)
    previous=core.life.cfg.replay_interval_ms
    _require(core.chemistry.time_ms+DELAY_TICKS*1000<DELAY_REPLAY_INTERVAL_MS,
             "Wave67 bounded replay admission hold unavailable")
    try:
        # Existing physical scheduler gate, common to both delay arms.
        core.life.cfg.replay_interval_ms=DELAY_REPLAY_INTERVAL_MS
        wait=_retention_wait(core,sleep=False,ticks=DELAY_TICKS,check_time=check_time)
    finally:
        core.life.cfg.replay_interval_ms=previous
    _require(wait["replay_attempts"]==0,"Additional replay escaped the Wave67 delay hold")
    after=reservoir_snapshot(core,journal)
    recall=observe(drive_journal=journal) if core.chemistry.is_awake else None
    diagnosis=diagnose_compartments(core,journal,recall,observe=observe,endpoint="delayed",
                applied_mass=applied_mass,check_time=check_time) if journal is not None and recall is not None else None
    return {"wait":wait,"replay_interval_hold_ms":DELAY_REPLAY_INTERVAL_MS,"original_replay_interval_ms":previous,
            "reservoir_before":before,"reservoir_after":after,
            "fast_l1_delta":after["fast_l1"]-before["fast_l1"],
            "slow_l1_delta":after["slow_l1"]-before["slow_l1"],
            "touched_fast_l1_delta":after["touched_fast_l1"]-before["touched_fast_l1"] if journal is not None else None,
            "touched_slow_l1_delta":after["touched_slow_l1"]-before["touched_slow_l1"] if journal is not None else None,
            "recall":recall,"delta_from_cycle6":retention_delta(intact,recall) if recall is not None else None,
            "compartment_readout":diagnosis,
            "status":"MATCHABLE_AWAKE_DELAY" if wait["awake_control_valid"] else "INCONCLUSIVE_PHASE_TRANSITION"}


def matched_delay(awake,specific):
    a,b=awake["delayed"],specific["delayed"]
    same_start=awake["start_sha256"]==specific["start_sha256"]
    matched=(same_start and a["wait"]["awake_control_valid"] and b["wait"]["awake_control_valid"]
             and a["reservoir_before"]["tick"]==b["reservoir_before"]["tick"]
             and a["reservoir_after"]["tick"]==b["reservoir_after"]["tick"])
    return {"same_trained_anchor":same_start,"matched_awake_delay":matched,
            "strict_comparison":retention_delta(a["recall"],b["recall"]) if matched else None,
            "release_permitted":False}
