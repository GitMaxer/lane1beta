"""Wave42: bounded, train-only gain search with a separately measured dev gate.

No live installation. The existing native teacher-forced seam is used with
explicit temporary gains; no target or fitted coefficient enters upstream
retrieval. Full free-generation/retention/release gates remain outside scope.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time

from ziwago.cognition.language.source_reliability import SOURCE_ROUTES, validate_source_gains
from tools.probes.causal_context_atlas import (
    ContextCase, capture_native_context_atlas, neurotrust_screen, _anchor_api,
    _digest, _require, _name, _int, _stats, _contrast, _validate_record, _native_rows,
)

PROTOCOL = "wave42.native_teacher_forced_source_gain.v1"
UNITY = {r: 1. for r in SOURCE_ROUTES}
SOURCE_KEYS = ("anchor_sha256", "runtime_source_sha256", "tokenizer_sha256", "start_tick")


@dataclass(frozen=True)
class GainPolicy:
    min_train_families: int = 3
    min_development_families: int = 2
    improvement_margin: float = .01
    family_nll_tolerance: float = .01
    eos_nll_tolerance: float = .01
    max_tick_ratio: float = 1.10

    def validate(self):
        _require(type(self.min_train_families) is int and self.min_train_families >= 2
                 and type(self.min_development_families) is int and self.min_development_families >= 2,
                 "Require independent families")
        for value in (self.improvement_margin, self.family_nll_tolerance,
                      self.eos_nll_tolerance, self.max_tick_ratio):
            _require(type(value) in (int,float) and math.isfinite(value), "Invalid gain policy")
        _require(self.improvement_margin > 0 and self.family_nll_tolerance >= 0
                 and self.eos_nll_tolerance >= 0 and self.max_tick_ratio >= 1.,
                 "Invalid gain policy")


def _key(g):
    g = validate_source_gains(g)
    return tuple(g[r] for r in SOURCE_ROUTES)


def _profiles(profiles):
    profiles = [validate_source_gains(g) for g in profiles]
    keys = [_key(g) for g in profiles]
    _require(1 < len(keys) <= 9 and keys[0] == _key(UNITY) and len(set(keys)) == len(keys)
             and all(sum(v != 1. for v in key) == 1 for key in keys[1:]),
             "Require unity followed by unique one-route profiles (max 8 trials)")
    return profiles


def profiles_from_atlas(atlas_report, policy=GainPolicy()):
    """Wave41 observations nominate trials, not gain estimates."""
    policy.validate()
    screened = neurotrust_screen(atlas_report, min_train_families=policy.min_train_families,
                                 margin=policy.improvement_margin)
    profiles = [dict(UNITY)]
    for route in screened["routes"]:
        r, status = route["route"], route["status"]
        if r not in SOURCE_ROUTES:
            continue
        if status == "retain_route_hypothesis":
            profiles.append(dict(UNITY, **{r: 1.125}))
        elif status == "candidate_for_bounded_gain_experiment":
            profiles.append(dict(UNITY, **{r: .875}))
    return profiles


def _validate_cue_receipt(row, profile):
    evidence = row["source_reliability"]
    _require(evidence["schema"] == "ziwago.mesh_source_reliability.v1"
             and evidence["status"] == "experimental_bounded_cue_gain"
             and validate_source_gains(evidence["source_gains"]) == profile
             and evidence["decoder_logit_path"] is False, "Missing explicit native gain receipt")
    norms = evidence["cue_norms_after_gain"]
    _require(set(norms) == set(SOURCE_ROUTES)
             and all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in norms.values()),
             "Invalid gain cue norms")
    active = [r for r in SOURCE_ROUTES if norms[r] > 0.]
    effective = [r for r in active if profile[r] != 1.]
    _require(evidence["active_sources"] == active and evidence["effective_nonunit_sources"] == effective
             and evidence["gate_applied"] is bool(effective), "Inconsistent effective cue receipt")


def inspect_gain_trials(records, profiles, *, split, policy=GainPolicy()):
    """Pure paired analysis; input consistency is not native provenance authentication."""
    policy.validate()
    profiles = _profiles(profiles)
    _require(split in ("train", "development"), "Reserve is forbidden")
    records = list(records)
    _require(bool(records), "Empty native gain trials")
    keys = [_key(g) for g in profiles]
    grouped, stimulus_families = {}, {}
    source = {k: records[0][k] for k in SOURCE_KEYS}
    for record in records:
        _validate_record(record, protocol=PROTOCOL)
        _require(record["split"] == split and all(record[k] == source[k] for k in SOURCE_KEYS),
                 "Mixed split or source anchor")
        key = _key(record["source_gains"])
        _require(key in keys, "Unexpected gain profile")
        _require(stimulus_families.setdefault(record["stimulus_sha256"],record["family_id"])
                 == record["family_id"], "Native stimulus assigned to multiple families")
        group = grouped.setdefault(record["case_id"],{})
        _require(key not in group, "Duplicate case and gain profile")
        group[key] = record
        for row in record["rows"]:
            _validate_cue_receipt(row, record["source_gains"])
    families = {}
    for case, group in grouped.items():
        _require(set(group) == set(keys), "Incomplete gain trials")
        base = group[keys[0]]
        families.setdefault(base["family_id"],[]).append(case)
        for record in group.values():
            _require(all(record[k] == base[k] for k in ("case_sha256","stimulus_sha256","family_id"))
                     and [(r["position"],r["target"],r["kind"]) for r in record["rows"]]
                     == [(r["position"],r["target"],r["kind"]) for r in base["rows"]],
                     "Case or target drift between gain profiles")

    comparisons = []
    min_families = policy.min_train_families if split == "train" else policy.min_development_families
    for key, profile in zip(keys[1:],profiles[1:]):
        route = next(r for r in SOURCE_ROUTES if profile[r] != 1.)
        family_results = []
        for family,cases in sorted(families.items()):
            base = [grouped[c][keys[0]] for c in sorted(cases)]
            trial = [grouped[c][key] for c in sorted(cases)]
            old_ticks = sum(r["physical_ticks"] for r in base)
            new_ticks = sum(r["physical_ticks"] for r in trial)
            reasons = []
            row = {"family_id":family, "case_count":len(cases), "baseline_ticks":old_ticks,
                   "trial_ticks":new_ticks, "tick_ratio":new_ticks/old_ticks}
            for kind,tolerance in (("content",policy.family_nll_tolerance),("eos",policy.eos_nll_tolerance)):
                a = [r for record in base for r in record["rows"] if r["kind"] == kind]
                b = [r for record in trial for r in record["rows"] if r["kind"] == kind]
                s0,s1,pair = _stats(a),_stats(b),_contrast([a,b])
                row[kind] = {"baseline":s0,"trial":s1,"contrast":pair}
                if pair["common_eventful"] != len(a):
                    reasons.append(kind+"_incomplete_common_events")
                elif pair["paired_mean_delta_nll"] > tolerance:
                    reasons.append(kind+"_nll_regression")
                if s1["correct"] < s0["correct"]:
                    reasons.append(kind+"_correctness_regression")
                if s1["eventful_candidate_misses"] > s0["eventful_candidate_misses"]:
                    reasons.append(kind+"_candidate_miss_regression")
            if row["tick_ratio"] > policy.max_tick_ratio:
                reasons.append("physical_tick_cost")
            effective = sum(route in r["source_reliability"]["effective_nonunit_sources"]
                            for record in trial for r in record["rows"] if r["kind"] == "content")
            if not effective:
                reasons.append("no_effective_content_cue")
            row.update(effective_content_positions=effective, rejection_reasons=reasons)
            family_results.append(row)
        deltas = [f["content"]["contrast"]["paired_mean_delta_nll"] for f in family_results]
        macro = sum(deltas)/len(deltas) if all(d is not None for d in deltas) else None
        reasons = []
        if len(families) < min_families:
            reasons.append("insufficient_independent_families")
        if any(f["rejection_reasons"] for f in family_results):
            reasons.append("family_guard_failed")
        if macro is None or macro > -policy.improvement_margin:
            reasons.append("insufficient_macro_improvement")
        comparisons.append({"source_gains":profile,"route":route,"family_macro_delta_nll":macro,
                            "families":family_results,"rejection_reasons":reasons,"eligible":not reasons})
    ordered = [grouped[c][k] for c in sorted(grouped) for k in keys]
    return {"schema":"ziwago.neurotrust_gain_trials.v1","protocol":PROTOCOL,"split":split,
            "source":source,"evidence_kind":"caller_supplied_records","records_sha256":_digest(ordered),
            "family_ids":sorted(families),"stimulus_sha256":sorted(stimulus_families),
            "case_count":len(grouped),"policy":asdict(policy),"comparisons":comparisons,
            "release_permitted":False}


def select_train_profile(report):
    """Deterministic choice on TRAIN only; no development fallback or search."""
    _require(report["schema"] == "ziwago.neurotrust_gain_trials.v1" and report["split"] == "train",
             "Only train may select a candidate")
    eligible = [c for c in report["comparisons"] if c["eligible"]]
    selected = min(eligible,key=lambda c:(c["family_macro_delta_nll"],_key(c["source_gains"]))) if eligible else None
    return {"selected_gains": selected["source_gains"] if selected else None,
            "train_records_sha256":report["records_sha256"],"release_permitted":False}


def review_development(train_report, dev_report):
    """Compare only the already-selected profile, under the same fixed policy."""
    selected = select_train_profile(train_report)["selected_gains"]
    _require(selected is not None and dev_report["split"] == "development"
             and train_report["source"] == dev_report["source"]
             and train_report["policy"] == dev_report["policy"]
             and not set(train_report["family_ids"]) & set(dev_report["family_ids"])
             and not set(train_report["stimulus_sha256"]) & set(dev_report["stimulus_sha256"])
             and len(dev_report["comparisons"]) == 1
             and dev_report["comparisons"][0]["source_gains"] == selected,
             "Development must evaluate the frozen train profile on disjoint families at the same anchor")
    passed = dev_report["comparisons"][0]["eligible"]
    return {"status":"DEVELOPMENT_CANDIDATE_NOT_RELEASED" if passed else "DEVELOPMENT_REJECTED",
            "selected_gains":selected,"development_guard_passed":passed,
            "train_records_sha256":train_report["records_sha256"],
            "development_records_sha256":dev_report["records_sha256"],
            "free_generation_verified":False,"retention_verified":False,
            "gate_installed":False,"release_permitted":False}


def _prepare(core,cases):
    eos = core.eos_token_id
    _require(core.life.cfg.language_full_window and _int(eos) and eos in core.spiking_language_loop.token_to_col,
             "Complete native language windows and registered EOS required")
    prepared, families, stimuli = [],{},{}
    with core.evaluation_context():
        for case in cases:
            _require(type(case) is ContextCase and case.split in ("train","development")
                     and all(_name(x) for x in (case.case_id,case.family_id,case.prompt,case.reference)),
                     "Invalid native case; reserve forbidden")
            _require(families.setdefault(case.family_id,case.split) == case.split,"Family leakage")
            stimulus = _digest(tuple(core.encode_text(case.prompt)))
            _require(stimuli.setdefault(stimulus,case.family_id) == case.family_id,"Native stimulus leakage")
            answer = tuple(core.encode_text(case.reference))
            _require(answer and len(answer) < core.dendritic_plateau_readout.max_pos and eos not in answer
                     and all(t in core.spiking_language_loop.token_to_col for t in answer),
                     "Complete registered response with EOS room required")
            prepared.append((case,answer,stimulus))
    _require(len({c.case_id for c,_,_ in prepared}) == len(prepared), "Duplicate case identity")
    return prepared,eos


def capture_native_gain_trials(core,cases,profiles,*,anchor_path,anchor_receipt,
                               disposable=False,max_positions=512,max_physical_ticks=8192,max_seconds=300.,
                               policy=GainPolicy()):
    """Exact-anchor native gain intervention, cooperative per-arm budgets."""
    _require(disposable is True,"Explicit disposable Flat required")
    _require(all(type(b) is int and b>0 for b in (max_positions,max_physical_ticks))
             and type(max_seconds) in (int,float) and math.isfinite(max_seconds) and max_seconds>0,
             "Invalid gain capture budget")
    policy.validate()
    profiles = _profiles(profiles)
    cases = tuple(cases)
    _require(cases and all(type(c) is ContextCase for c in cases)
             and len({c.split for c in cases}) == 1,"One explicit split per gain capture")
    start = time.monotonic()
    def check_time():
        if time.monotonic()-start >= max_seconds:
            raise TimeoutError("Gain capture time budget exhausted; no partial report")
    preflight,assert_current = _anchor_api()
    proof = preflight(core,anchor_path,anchor_receipt)
    anchor = anchor_receipt["anchor"]
    _require(proof["status"]=="EXACT_ANCHOR_VERIFIED" and proof["anchor"]==anchor
             and proof["restore_verified"] is True and proof["original_restored"] is True,
             "Exact preflight required")
    try:
        prepared,eos = _prepare(core,cases)
    finally:
        assert_current(core,anchor_receipt)
    _require(len(profiles)*sum(len(a)+1 for _,a,_ in prepared)<=max_positions,"Gain position budget exceeded")
    records,used = [],0
    for case,answer,stimulus in prepared:
        for profile in profiles:
            check_time()
            assert_current(core,anchor_receipt)
            try:
                result = core.teacher_forced_likelihood(case.prompt,case.reference,
                                                        native_trace_diagnostics=True,source_gains=profile)
            finally:
                assert_current(core,anchor_receipt)
            _require(result.get("start_physical_tick")==anchor["physical_tick"]
                     and result.get("source_gains")==profile and result.get("use_tdr") is True
                     and result.get("ablation")=={}, "Native gain arm or anchor mismatch")
            rows = _native_rows(result,answer,eos)
            for row,raw in zip(rows,[*result["token_rank_trace"],result["termination"]]):
                row["source_reliability"]=raw["source_reliability"]
                _validate_cue_receipt(row,profile)
            record = {"case_id":case.case_id,"family_id":case.family_id,"split":case.split,
                      "case_sha256":_digest(vars(case)),"stimulus_sha256":stimulus,"protocol":PROTOCOL,
                      "anchor_sha256":anchor["runtime_sha256"],"restored_sha256":anchor["runtime_sha256"],
                      "runtime_source_sha256":anchor["runtime_source_sha256"],
                      "tokenizer_sha256":anchor["tokenizer_sha256"],"start_tick":anchor["physical_tick"],
                      "physical_ticks":result["measured_physical_ticks"],"source_gains":profile,"rows":rows}
            _validate_record(record,protocol=PROTOCOL)
            used += record["physical_ticks"]
            _require(used<=max_physical_ticks,"Gain physical tick budget exhausted; no partial report")
            records.append(record)
            check_time()
    report=inspect_gain_trials(records,profiles,split=cases[0].split,policy=policy)
    assert_current(core,anchor_receipt)
    check_time()
    report.update(evidence_kind="native_teacher_forced_rollback_verified",source_restored=True,
                  physical_ticks_including_prefill=used,anchor_file_sha256=proof["file_sha256"])
    return {"report":report,"records":records}


def run_neurotrust_calibration(core,train_cases,development_cases,*,anchor_path,anchor_receipt,
                               disposable=False,max_cases=16,max_positions=1024,
                               max_physical_ticks=16384,max_seconds=600.,policy=GainPolicy()):
    """Fresh Wave41 train atlas -> train-only selection -> one dev profile.

    Never accesses reserve or installs the selected gains. Budget is shared
    across all three stages; the source revision requires a NEW private anchor.
    """
    _require(disposable is True,"Explicit disposable Flat required")
    policy.validate()
    train,dev=tuple(train_cases),tuple(development_cases)
    _require(all(type(b) is int and b>0 for b in (max_cases,max_positions,max_physical_ticks))
             and type(max_seconds) in (int,float) and math.isfinite(max_seconds) and max_seconds>0,
             "Invalid calibration budget")
    _require(train and dev and len(train)+len(dev)<=max_cases
             and all(type(c) is ContextCase and c.split=="train" for c in train)
             and all(type(c) is ContextCase and c.split=="development" for c in dev),
             "Explicit train/development cases required")
    started=time.monotonic()
    _,assert_current=_anchor_api()
    assert_current(core,anchor_receipt)
    try:
        # Validate identities for both splits before any experiment. No dev
        # model outcomes are observed or used in hypothesis/selection.
        _prepare(core,train+dev)
    finally:
        assert_current(core,anchor_receipt)
    positions,ticks=0,0
    def remaining():
        limits={"max_positions":max_positions-positions,"max_physical_ticks":max_physical_ticks-ticks,
                "max_seconds":max_seconds-(time.monotonic()-started)}
        _require(all(v>0 for v in limits.values()),"Shared calibration budget exhausted")
        return limits
    def charge(result):
        nonlocal positions,ticks
        positions+=sum(len(r["rows"]) for r in result["records"])
        ticks+=sum(r["physical_ticks"] for r in result["records"])
    common={"anchor_path":anchor_path,"anchor_receipt":anchor_receipt,"disposable":True}
    atlas=capture_native_context_atlas(core,train,include_pairs=False,max_cases=max_cases,**common,**remaining())
    charge(atlas)
    profiles=profiles_from_atlas(atlas["report"],policy)
    result={"schema":"ziwago.neurotrust_calibration.v1","atlas":atlas,"train":None,"development":None,
            "selected_gains":None,"status":"NO_SUPPORTED_ROUTE_HYPOTHESIS","release_permitted":False,
            "gate_installed":False,"reserve_evaluated":False}
    if len(profiles)>1:
        fitted=capture_native_gain_trials(core,train,profiles,policy=policy,**common,**remaining())
        charge(fitted)
        result["train"]=fitted
        selected=select_train_profile(fitted["report"])["selected_gains"]
        result.update(selected_gains=selected,status="NO_ELIGIBLE_TRAIN_PROFILE")
        if selected is not None:
            measured=capture_native_gain_trials(core,dev,[dict(UNITY),selected],policy=policy,**common,**remaining())
            charge(measured)
            result["development"]=measured
            result.update(review_development(fitted["report"],measured["report"]))
    assert_current(core,anchor_receipt)
    _require(time.monotonic()-started<max_seconds,"Shared calibration time exhausted")
    result.update(attempted_positions=positions,physical_ticks_including_prefill=ticks,
                  source_restored=True,elapsed_seconds=time.monotonic()-started)
    return result
