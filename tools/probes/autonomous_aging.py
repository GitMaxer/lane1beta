"""Wave68 replay-history × native FF aging, exact-anchor factorial."""
from tools.probes.causal_context_atlas import _require
from tools.probes.compartment_readout import DELAY_TICKS, DELAY_REPLAY_INTERVAL_MS, reservoir_snapshot
from tools.probes.read_first_consolidation import _branch, _retention_wait, retention_delta
from ziwago.organism.retention_aging import aging_scope
from ziwago.organism.readout_coupling import compare_readouts
from ziwago.organism.decoder_margin import compare_drives, compare_margins
from ziwago.scco.replay_mass import MASS_TOL


def _pairs(journal):
    if journal is None:
        return []
    entries = []
    for cid in sorted(journal.columns):
        s, f, syn, _, _, _, _, mask = journal._certificates(cid)
        if bool(mask.any()):
            entries.append((cid, mask.clone(), syn.w_slow[mask].clone(),
                            syn.w_fast[mask].clone(), s["first"][mask].clone(),
                            f["first"][mask].clone()))
    return entries


def _snapshot_pairs(core, pairs):
    from ziwago.scco.compartment_journal import _effective
    out = {}
    for cid, mask, *_ in pairs:
        syn = core.moe_cortex.columns[cid].w_ff
        s, f = syn.w_slow[mask].clone(), syn.w_fast[mask].clone()
        out[cid] = {"slow": s, "fast": f, "sum": s + f,
                    "effective": _effective(syn, syn.w_slow, syn.w_fast)[mask]}
    return out


def _reverse(core, pairs):
    import torch
    with torch.no_grad():
        for cid, mask, old_s, old_f, first_s, first_f in pairs:
            syn = core.moe_cortex.columns[cid].w_ff
            _require(torch.equal(old_s, syn.w_slow[mask]) and torch.equal(old_f, syn.w_fast[mask]),
                     "Wave68 unmatched endpoint reversal support")
            syn.w_slow[mask] = first_s
            syn.w_fast[mask] = first_f


def compare_pair_reservoirs(intact, reversed_):
    """Same certified contacts, observed native rounded sums and effective weights."""
    from ziwago.organism.trainer_handoff import data_sha256
    _require(set(intact) == set(reversed_), "Unmatched paired contact columns")
    columns = []
    for cid, a in intact.items():
        b = reversed_[cid]
        row = {"column_id": cid, "contacts": int(a["slow"].numel())}
        for field in ("slow", "fast", "sum", "effective"):
            x, y = a[field], b[field]
            _require(x.shape == y.shape and x.dtype == y.dtype, "Unmatched paired reservoirs")
            row[field] = {"difference_l1": float((x.double()-y.double()).abs().sum()),
                          "intact_minus_reversed_abs_l1": float(x.double().abs().sum()-y.double().abs().sum()),
                          "changed_contacts": int((x != y).sum()),
                          "intact_sha256": data_sha256(x), "reversed_sha256": data_sha256(y)}
        columns.append(row)
    return {"columns": columns, "contacts": sum(r["contacts"] for r in columns),
            **{f: {k: sum(r[f][k] for r in columns) for k in
                   ("difference_l1", "intact_minus_reversed_abs_l1", "changed_contacts")}
               for f in ("slow", "fast", "sum", "effective")}}


def _match(a, b):
    return (a["wait"]["awake_control_valid"] and b["wait"]["awake_control_valid"]
            and a["recall"] is not None and b["recall"] is not None
            and a["reservoir_before"]["tick"] == b["reservoir_before"]["tick"]
            and a["reservoir_after"]["tick"] == b["reservoir_after"]["tick"])


def _compare(core, a, b, *, drives=False):
    matched = _match(a, b)
    return {"matched_awake": matched,
            "retention": retention_delta(a["recall"], b["recall"]) if matched else None,
            "readout": compare_readouts(a["recall"], b["recall"], core.eos_token_id) if matched else None,
            "margins": compare_margins(a["recall"], b["recall"]) if matched else None,
            "drives": compare_drives(a["recall"], b["recall"]) if matched and drives else None}


def retention_factorial(core, *, journal, intact, observe, applied_mass, check_time, threshold_gain=False, threshold_observe=False, origin_match=False, selective_clearance=False, cue_excitability=False,dendritic_cue=False,origin_cue=False,transport_origin=False):
    threshold_probe=threshold_gain or threshold_observe
    import torch
    from ziwago.organism.native_slot_bundle import export_native_bundle
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.scco.fresh_replay import current_fresh_replay
    _require(current_fresh_replay(core) is None and core.chemistry.is_awake,
             "Wave68 requires awake endpoint outside custom replay scope")
    anchor = export_native_bundle(core)["export_sha256"]
    certificate = journal.endpoint() if journal is not None else None
    if journal is not None:
        _require(journal.core is core and not journal.active
                 and abs(certificate["actual_native_l1"]-applied_mass) <= MASS_TOL,
                 "Unmatched Wave68 replay journal")
    with torch.no_grad():
        pairs = _pairs(journal)
    origin_edits,origin_receipt={},None
    if origin_match:
        from ziwago.scco.origin_pair import plan_origin_reversals
        _require(journal is not None and threshold_observe and not threshold_gain,
                 "Wave71 requires exclusive passive journal endpoint")
        origin_edits,origin_receipt=plan_origin_reversals(journal)
    clearance_plan=None
    modes=("stock", "autonomous_ff")
    if selective_clearance:
        from ziwago.organism.replay_clearance import ClearancePlan
        _require(journal is not None and threshold_observe and not threshold_gain and not origin_match,
                 "Wave73 requires exclusive passive certified replay endpoint")
        clearance_plan=ClearancePlan(journal, DELAY_TICKS)
        modes=(*modes,"selective_ff")
    cue_plan=None
    _require(not cue_excitability or clearance_plan is not None,"Wave74 needs certified Wave73 endpoint")
    _require(not dendritic_cue or cue_excitability,"Wave75 needs Wave74 native plan")
    _require(not origin_cue or dendritic_cue,"Wave76 needs Wave75 native plan")
    _require(not transport_origin or origin_cue,"Wave77 needs Wave76 origin certificate")
    if cue_excitability:
        from ziwago.organism.replay_excitability import ReplayCuePlan
        cue_plan=ReplayCuePlan(clearance_plan,dendritic=dendritic_cue,origin_journal=journal if origin_cue else None)
    support = [{"column_id": c, "contacts": int(mask.sum()), "indices_sha256": data_sha256(mask.nonzero())}
               for c, mask, *_ in pairs]
    previous = core.life.cfg.replay_interval_ms
    _require(core.chemistry.time_ms + DELAY_TICKS*1000 < DELAY_REPLAY_INTERVAL_MS,
             "Wave68 bounded replay admission hold unavailable")
    arms, vectors = {}, {}
    for mode in modes:
        designs=[("intact",[])]
        if journal is not None:
            designs.append(("pair_reversed",pairs))
        designs.extend((k+"_reversed",v) for k,v in origin_edits.items())
        for intervention,edits in designs:
            check_time()
            reverse=intervention=="pair_reversed"
            name=mode+"_"+intervention
            with _branch(core) as start:
                _require(start == anchor, "Wave68 unmatched factorial endpoint")
                if edits:
                    _reverse(core, edits)
                transport=None
                transport_receipt=None
                read_plan=cue_plan
                if transport_origin and mode=="selective_ff":
                    from ziwago.organism.origin_transport import SlowOriginTransport
                    transport=SlowOriginTransport(cue_plan.origin_plan,clearance_plan)
                before = reservoir_snapshot(core, journal)
                with torch.no_grad():
                    v0 = _snapshot_pairs(core, pairs)
                try:
                    core.life.cfg.replay_interval_ms = DELAY_REPLAY_INTERVAL_MS
                    with aging_scope(core, mode, ticks=DELAY_TICKS,
                                     clearance_plan=clearance_plan if mode=="selective_ff" else None,
                                     origin_transport=transport) as scope:
                        wait = _retention_wait(core, sleep=False, ticks=DELAY_TICKS, check_time=check_time)
                    clocks = scope.summary()
                finally:
                    core.life.cfg.replay_interval_ms = previous
                _require(wait["replay_attempts"] == 0, "Additional replay escaped Wave68 hold")
                if transport is not None:
                    import copy
                    read_plan=copy.copy(cue_plan)
                    read_plan.origin_plan,transport_receipt=transport.seal()
                after = reservoir_snapshot(core, journal)
                with torch.no_grad():
                    v1 = _snapshot_pairs(core, pairs)
                recall = None
                gain_reads = {}
                cue_reads = {}
                cue_repeat = None
                observer_repeat = None
                if core.chemistry.is_awake:
                    recall = observe(drive_journal=journal, **({"threshold_mode":"observe"} if threshold_probe else {}))
                    if threshold_probe and mode == "autonomous_ff":
                        from ziwago.organism.threshold_recall import MODES
                        # Exact source and clock must stay unchanged between every read.
                        read_anchor=export_native_bundle(core)["export_sha256"]
                        if journal is not None and intervention=="intact":
                            check_time()
                            plain=observe(drive_journal=journal)
                            observer_repeat=plain=={k:{f:v for f,v in r.items() if f!="wave69_threshold"} for k,r in recall.items()}
                            _require(observer_repeat,"Wave69 passive comparator observer altered baseline recall")
                        for gain in (MODES[1:] if threshold_gain else ()):
                            check_time()
                            gain_reads[gain]=observe(drive_journal=journal,threshold_mode=gain)
                            _require(export_native_bundle(core)["export_sha256"]==read_anchor,
                                     "Wave69 gain read altered durable endpoint")
                if cue_plan is not None and mode=="selective_ff" and recall is not None:
                    from ziwago.organism.replay_excitability import CUE_MODES
                    from tools.probes.cue_excitability import strip_cue
                    read_anchor=export_native_bundle(core)["export_sha256"]
                    from ziwago.organism.cue_dendritic import DENDRITIC_MODES
                    from ziwago.organism.replay_origin_cue import ORIGIN_MODES
                    modes_to_read=("cue_instant",*ORIGIN_MODES) if origin_cue else (*CUE_MODES,*(DENDRITIC_MODES if dendritic_cue else ()))
                    for cue_mode in ("observe",*modes_to_read):
                        check_time()
                        cue_reads[cue_mode]=observe(drive_journal=journal,threshold_mode=cue_mode,cue_plan=read_plan)
                        _require(export_native_bundle(core)["export_sha256"]==read_anchor,
                                 "Wave74 read changed native endpoint")
                    cue_repeat=strip_cue(cue_reads["observe"])==recall
                    _require(cue_repeat,"Wave74 passive cue receipt altered native recall")
                vectors[name] = (v0, v1)
                arms[name] = {"start_sha256": start, "paired_reversed": reverse,
                    "mode": mode, "wait": wait, "clock": clocks,
                    **({"origin_component":intervention.removesuffix("_reversed")
                        if intervention in ("fresh_post_reversed","carried_reversed") else None} if origin_match else {}),
                    "reservoir_before": before, "reservoir_after": after,
                    "fast_l1_delta": after["fast_l1"]-before["fast_l1"],
                    "slow_l1_delta": after["slow_l1"]-before["slow_l1"],
                    "recall": recall, "delta_from_cycle6": retention_delta(intact, recall) if recall is not None else None,
                    **({"gain_reads":gain_reads,"observer_repeat":observer_repeat} if threshold_probe else {}),
                    **({"cue_reads":cue_reads,"cue_repeat":cue_repeat} if cue_plan is not None else {}),
                    **({"origin_transport":transport_receipt} if transport is not None else {})}
            _require(export_native_bundle(core)["export_sha256"] == anchor,
                     "Wave68 factorial failed exact rollback")
    comparison = {"aging_intact": _compare(core, arms["stock_intact"], arms["autonomous_ff_intact"],
                                           drives=journal is not None)}
    mass = {}
    if journal is not None:
        for mode in modes:
            i, r = mode+"_intact", mode+"_pair_reversed"
            mass[mode] = {"before": compare_pair_reservoirs(vectors[i][0], vectors[r][0]),
                          "after": compare_pair_reservoirs(vectors[i][1], vectors[r][1])}
            comparison[mode+"_pair"] = _compare(core, arms[r], arms[i], drives=True)
        comparison["aging_reversed"] = _compare(core, arms["stock_pair_reversed"], arms["autonomous_ff_pair_reversed"], drives=True)
        _require(journal.endpoint() == certificate and not journal.active, "Wave68 changed source replay journal")
        _require(mass["stock"]["before"] == mass["autonomous_ff"]["before"],
                 "Wave68 unequal starting paired dose")
        if selective_clearance:
            _require(mass["autonomous_ff"]["before"]==mass["selective_ff"]["before"],
                     "Wave73 unmatched starting paired dose")
            for suffix in ("intact","pair_reversed"):
                a,b=(arms[age+"_"+suffix] for age in ("autonomous_ff","selective_ff"))
                comparison["selective_vs_autonomous_"+suffix]=_compare(core,a,b,drives=True)
        if not pairs:
            for mode in modes:
                _require(arms[mode+"_intact"]["recall"] == arms[mode+"_pair_reversed"]["recall"],
                         "Null Wave68 reversal changed recall")
    matched = all(v["matched_awake"] for v in comparison.values())
    interaction = None
    if matched and pairs:
        interaction = {k: mass["autonomous_ff"]["after"][k]["intact_minus_reversed_abs_l1"]
                          - mass["stock"]["after"][k]["intact_minus_reversed_abs_l1"]
                       for k in ("slow", "fast", "sum", "effective")}
    threshold_comparisons={}
    if threshold_probe:
        from ziwago.organism.threshold_recall import compare_threshold, MODES
        def compare(a,b):
            return {"threshold":compare_threshold(a,b),"readout":compare_readouts(a,b,core.eos_token_id),
                    "margin":compare_margins(a,b),
                    "drives":compare_drives(a,b) if journal is not None else None,
                    "retention":retention_delta(a,b)}
        for name,arm in arms.items():
            if arm["wait"]["awake_control_valid"] and arm["recall"] is not None:
                for mode,panel in arm["gain_reads"].items():
                    threshold_comparisons[name+"_"+mode]=compare(arm["recall"],panel)
        if journal is not None:
            for age in modes:
                a,b=arms[age+"_pair_reversed"],arms[age+"_intact"]
                if _match(a,b):
                    threshold_comparisons[age+"_pair_observe"]=compare(a["recall"],b["recall"])
                    for mode in MODES[1:]:
                        if mode in a["gain_reads"] and mode in b["gain_reads"]:
                            threshold_comparisons[age+"_pair_"+mode]=compare(a["gain_reads"][mode],b["gain_reads"][mode])
    clearance_report=None
    if selective_clearance:
        # Difference of paired differences (intact minus reversal), with
        # identical source and fixed rates. Report realized dose separately:
        # multiplicative rates do not guarantee equal absolute mass removal.
        controls={suffix:arms["selective_ff_"+suffix]["clock"]
                  for suffix in ("intact","pair_reversed")}
        _require(all(c["clearance_plan"]==clearance_plan.receipt for c in controls.values()),
                 "Wave73 changed rate plan between histories")
        pairs_matched=all(comparison.get(k,{}).get("matched_awake",False)
                          for k in ("autonomous_ff_pair","selective_ff_pair",
                                    "selective_vs_autonomous_intact","selective_vs_autonomous_pair_reversed"))
        contrast=None
        if pairs_matched:
            contrast={field:mass["selective_ff"]["after"][field]["difference_l1"]-
                        mass["autonomous_ff"]["after"][field]["difference_l1"]
                      for field in ("slow","fast","sum","effective")}
        for suffix in ("intact","pair_reversed"):
            a,b=(arms[age+"_"+suffix] for age in ("autonomous_ff","selective_ff"))
            if _match(a,b):
                threshold_comparisons["selective_vs_autonomous_"+suffix]=compare(a["recall"],b["recall"])
        clearance_report={"plan":clearance_plan.receipt,"physical_ticks":2*DELAY_TICKS,
            "actual_extra_l1":{k:c["extra_fast_l1"] for k,c in controls.items()},
            "actual_clearance_writes":{k:c["clearance_writes"] for k,c in controls.items()},
            "same_rates":True,"paired_matched_awake":pairs_matched,"paired_difference_l1_change":contrast,
            "status":"MATCHED_LOCAL_RATE_FACTORIAL" if pairs_matched else "INCONCLUSIVE_PHASE_TRANSITION",
            "release_permitted":False}
        if pairs_matched and not clearance_plan.receipt["eligible_contacts"]:
            for suffix in ("intact","pair_reversed"):
                _require(arms["autonomous_ff_"+suffix]["recall"]==arms["selective_ff_"+suffix]["recall"],
                         "Empty Wave73 rate plan changed recall")
    cue_report=None
    if cue_plan is not None:
        from tools.probes.cue_excitability import summarize,compare_dose
        from ziwago.organism.replay_excitability import CUE_MODES
        from ziwago.organism.cue_dendritic import DENDRITIC_MODES
        from tools.probes.cue_excitability import reachability
        from ziwago.organism.replay_origin_cue import ORIGIN_MODES
        from tools.probes.cue_excitability import summarize_origin,strip_cue
        active_modes=("cue_instant",*ORIGIN_MODES) if origin_cue else (*CUE_MODES,*(DENDRITIC_MODES if dendritic_cue else ()))
        cu,co,paired={},{},{}
        transport_match=None
        if transport_origin:
            from ziwago.organism.origin_transport import clock_match
            transport_match=clock_match(arms["selective_ff_intact"].get("origin_transport"),
                                        arms["selective_ff_pair_reversed"].get("origin_transport"))
        for suffix in ("intact","pair_reversed"):
            a=arms["selective_ff_"+suffix]
            if not a["wait"]["awake_control_valid"] or not a["cue_reads"]:
                continue
            p=a["cue_reads"]
            cu[suffix]={"summaries":{k:summarize(v) for k,v in p.items()},
                        "dose_comparison":compare_dose(p["cue_origin_compete"],p["cue_origin_matched"]) if origin_cue else compare_dose(p["cue_local"],p["cue_diffuse"]),
                        "observer_repeat":a["cue_repeat"]}
            co[suffix]={k:compare(p["observe"],p[k]) for k in active_modes}
            if origin_cue:
                cu[suffix]["origin_summaries"]={k:summarize_origin(v) for k,v in p.items()}
                if transport_origin:
                    cu[suffix]["transport"]=a["origin_transport"]
                co[suffix]["competition_vs_matched"]=compare(p["cue_origin_matched"],p["cue_origin_compete"])
                co[suffix]["origin_vs_instant"]=compare(p["cue_instant"],p["cue_origin_pool"])
                if suffix=="pair_reversed":
                    for k in ORIGIN_MODES:
                        _require(all(not v["wave69_threshold"].get("cue_dose",{}).get("actual_l1_mv",0.) for v in p[k].values()),
                                 "Wave76 reversed endpoint emitted origin dose")
                        _require(strip_cue(p[k],strip_mode=True)==strip_cue(p["observe"],strip_mode=True),
                                 "Wave76 reversed zero-dose trajectory changed passive recall")
            else:
                co[suffix]["local_vs_diffuse"]=compare(p["cue_diffuse"],p["cue_local"])
            if dendritic_cue and not origin_cue:
                cu[suffix]["reachability"]=reachability(p["observe"])
                cu[suffix]["dendritic_dose_comparison"]={
                    k:compare_dose(p["cue_dendritic"],p[k]) for k in ("cue_instant","cue_dendritic_diffuse")}
                co[suffix]["dendritic_vs_instant"]=compare(p["cue_instant"],p["cue_dendritic"])
                co[suffix]["dendritic_vs_diffuse"]=compare(p["cue_dendritic_diffuse"],p["cue_dendritic"])
        if set(cu)=={"intact","pair_reversed"}:
            a,b=(arms["selective_ff_"+k] for k in ("pair_reversed","intact"))
            if _match(a,b) and transport_match is not False:
                paired={k:compare(a["cue_reads"][k],b["cue_reads"][k]) for k in ("observe",*active_modes)}
        cue_report={"plan":cue_plan.receipt,"histories":cu,"within_history":co,"paired":paired,
                    "matched_awake":bool(paired),"release_permitted":False,
                    "status":("MATCHED_TRANSPORTED_CUE_FACTORIAL" if transport_origin else "MATCHED_CUE_FACTORIAL") if paired else
                             "INCONCLUSIVE_CLOCK_TRANSPORT_MISMATCH" if transport_match is False else "INCONCLUSIVE_PHASE_TRANSITION",
                    **({"matched_transport_law":transport_match,
                        "positive_competition_exercised":{h:any(z["actual_l1_mv"]>0 for z in v["summaries"]["cue_origin_compete"].values())
                            for h,v in cu.items()}} if transport_origin else {})}
    origin_report=None
    if origin_match:
        origin_report={"plan":origin_receipt,"comparisons":{},"physical_ticks":len(origin_edits)*2*DELAY_TICKS,
                       "matched_dose_and_awake":False,"release_permitted":False}
        if origin_edits:
            from ziwago.scco.origin_pair import ORIGIN_MATCH
            comparisons=origin_report["comparisons"]
            for age in ("stock","autonomous_ff"):
                i=age+"_intact"
                for k in ORIGIN_MATCH:
                    r=age+"_"+k+"_reversed"
                    p=origin_receipt["plans"][k]
                    before=compare_pair_reservoirs(vectors[i][0],vectors[r][0])
                    after=compare_pair_reservoirs(vectors[i][1],vectors[r][1])
                    _require(abs(before["slow"]["difference_l1"]-p["slow_l1"])<=MASS_TOL
                             and abs(before["fast"]["difference_l1"]-p["fast_l1"])<=MASS_TOL,
                             "Wave71 actual origin dose disagrees with certified plan")
                    is_matched=_match(arms[r],arms[i])
                    comparisons[age+"_"+k]={"before":before,"after":after,"matched_awake":is_matched,
                        "readout":compare(arms[r]["recall"],arms[i]["recall"]) if is_matched else None}
                a,b=(arms[age+"_"+k+"_reversed"] for k in ORIGIN_MATCH)
                is_matched=_match(a,b)
                comparisons[age+"_fresh_vs_carried"]={"matched_awake":is_matched,
                    "readout":compare(a["recall"],b["recall"]) if is_matched else None}
            for k in ORIGIN_MATCH:
                x,y=(comparisons[age+"_"+k] for age in ("stock","autonomous_ff"))
                _require(x["before"]==y["before"],"Wave71 origin dose differs across aging modes")
                origin_report.setdefault("mass_interaction",{})[k]={
                    f:y["after"][f]["intact_minus_reversed_abs_l1"]-x["after"][f]["intact_minus_reversed_abs_l1"]
                    for f in ("slow","fast","sum","effective")} if x["matched_awake"] and y["matched_awake"] else None
            origin_report["matched_dose_and_awake"]=origin_receipt["matched"] and all(
                v["matched_awake"] for v in comparisons.values())
        origin_report["status"]=("MATCHED_ORIGIN_COMPONENTS" if origin_report["matched_dose_and_awake"]
                                 else "INCONCLUSIVE_ORIGIN_DOSE_OR_PHASE")
    return {"anchor_sha256": anchor, "source_restored": True, "release_permitted": False,
            "delay_ticks": DELAY_TICKS, "replay_interval_hold_ms": DELAY_REPLAY_INTERVAL_MS,
            "original_replay_interval_ms": previous, "certificate": certificate,
            "paired_support": support, "paired_contacts": sum(r["contacts"] for r in support),
            "arms": arms, "comparisons": comparison, "paired_mass": mass,
            "matched_awake": matched, "mass_interaction": interaction,
            **({"threshold_comparisons":threshold_comparisons} if threshold_probe else {}),
            **({"origin_probe":origin_report} if origin_match else {}),
            **({"clearance_probe":clearance_report} if selective_clearance else {}),
            **({"cue_probe":cue_report} if cue_excitability else {}),
            "status": "MATCHED_NATIVE_FACTORIAL_ONLY" if matched else "INCONCLUSIVE_PHASE_TRANSITION"}


def matched_aging(awake, specific):
    a, b = awake["aging_factorial"], specific["aging_factorial"]
    same_start = awake["start_sha256"] == specific["start_sha256"]
    comparisons = {}
    for mode in ("stock", "autonomous_ff"):
        i, j = a["arms"][mode+"_intact"], b["arms"][mode+"_intact"]
        matched = same_start and _match(i, j)
        comparisons[mode] = {"matched_awake_delay": matched,
                             "descriptive_retention": retention_delta(i["recall"], j["recall"]) if matched else None}
    return {"same_trained_anchor": same_start, "cross_history_descriptive_only": True,
            "comparisons": comparisons, "release_permitted": False}
