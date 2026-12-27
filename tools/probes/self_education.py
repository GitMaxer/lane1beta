"""Wave43: observation-driven, bounded train-only curriculum for Flat.

One cycle = native diagnostic atlas -> new train tasks -> optional detached
TRACE-FIRST candidate. No candidate installation or autonomous live learning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import defaultdict
import math
import time

from ziwago.cognition.language import trace_corpus as tc
from tools.probes.causal_context_atlas import (
    ContextCase, DEFAULT_ROUTES, analyze_context_atlas, capture_native_context_atlas,
    intervention_arms, neurotrust_screen, _anchor_api, _contrast, _digest,
    _require, _sha, _stats,
)


@dataclass(frozen=True)
class EducationPolicy:
    max_corpus_records: int = 100_000
    max_diagnostic_cases: int = 8
    diagnostic_per_family: int = 2
    max_diagnostic_positions: int = 512  # all arms, including EOS
    max_physical_ticks: int = 8192
    fit_position_budget: int = 128
    max_development_positions: int = 128
    max_candidates: int = 128
    max_per_family: int = 2
    high_content_nll: float = 1.0
    high_eos_nll: float = 1.0
    feedback_nll_margin: float = .01
    max_seconds: float = 300.

    def validate(self):
        for key in ("max_corpus_records","max_diagnostic_cases","diagnostic_per_family",
                    "max_diagnostic_positions","max_physical_ticks","fit_position_budget",
                    "max_development_positions","max_candidates","max_per_family"):
            value = getattr(self,key)
            _require(type(value) is int and value > 0, "Invalid education bound: "+key)
        for key in ("high_content_nll","high_eos_nll","feedback_nll_margin","max_seconds"):
            value = getattr(self,key)
            _require(type(value) in (int,float) and math.isfinite(value) and value > 0,
                     "Invalid education policy: "+key)


def _train_index(corpus, expected_sha, policy):
    policy.validate()
    _require(isinstance(corpus,tc.CompiledCorpus) and corpus.manifest.get("format")==tc.FORMAT
             and 0<len(corpus.records)<=policy.max_corpus_records, "Bounded compiled corpus required")
    _require(_sha(expected_sha) and corpus.manifest.get("records_sha256")==expected_sha
             and tc._record_stream_digest(asdict(r) for r in corpus.records)==expected_sha,
             "Corpus differs from independently pinned record digest")
    _require(_sha(corpus.manifest.get("tokenizer_sha256")) and
             corpus.manifest.get("eos_token_id")==tc.EOS_ID, "Compiled tokenizer/EOS mismatch")
    # Inspect identities/digests of all splits, never evaluate dev/reserve outcomes.
    corpus.verify_disjoint()
    train={r.key:r for r in corpus.shard("train")}
    _require(bool(train),"Empty train corpus")
    return train


def _case(record):
    # Connected components, not user-supplied family labels, enforce split boundaries.
    return ContextCase(record.key,record.component_id,record.raw.prompt,record.response,"train")


def _unambiguous(record):
    return record.teacher.acceptable_ids == (record.teacher.answer_ids,)


def _round_robin(groups, limit):
    """Deterministic bounded pool with one record per available family each round."""
    families=sorted(groups)
    collected=[]
    for i in range(max((len(groups[f]) for f in families),default=0)):
        for f in families:
            if i<len(groups[f]):
                collected.append(groups[f][i])
                if len(collected)>=limit:
                    return collected
    return collected


def choose_diagnostic_keys(corpus, *, expected_corpus_sha256, routes=DEFAULT_ROUTES,
                           include_pairs=False, policy=EducationPolicy(), keys=None):
    """Fixed train-only shortlist; leave a sibling for practice when possible."""
    train=_train_index(corpus,expected_corpus_sha256,policy)
    arms=len(intervention_arms(routes,include_pairs=include_pairs))
    if keys is not None:
        keys=tuple(keys)
        _require(0<len(keys)<=policy.max_diagnostic_cases and len(set(keys))==len(keys)
                 and all(k in train for k in keys),"Explicit unique train diagnostic keys required")
        records=[train[k] for k in keys]
        counts=defaultdict(int)
        for r in records: counts[r.component_id]+=1
        _require(max(counts.values())<=policy.diagnostic_per_family,"Diagnostic family cap exceeded")
        _require(sum(r.scored_positions for r in records)*arms<=policy.max_diagnostic_positions,
                 "Diagnostic all-arm position budget exceeded")
        return tuple(sorted(keys))
    groups=defaultdict(list)
    for r in sorted(train.values(),key=lambda r:r.key):
        if _unambiguous(r):
            groups[r.component_id].append(r)
    # For sequential diagnosis, retain at least one other unambiguous example
    # in a family if it has siblings. Singleton families can still be assessed.
    for family,rows in groups.items():
        limit=min(policy.diagnostic_per_family,max(1,len(rows)-1))
        groups[family]=rows[:limit]
    result=[]; spent=0
    for r in _round_robin(groups,sum(len(rows) for rows in groups.values())):
        cost=r.scored_positions*arms
        if spent+cost<=policy.max_diagnostic_positions:
            result.append(r.key);spent+=cost
            if len(result)==policy.max_diagnostic_cases:
                break
    return tuple(result)


def _validated_atlas(corpus, records, expected_sha, routes, include_pairs, policy):
    routes=tuple(routes)
    train=_train_index(corpus,expected_sha,policy)
    records=list(records)
    arms=len(intervention_arms(routes,include_pairs=include_pairs))
    _require(0<len(records)<=policy.max_diagnostic_cases*arms
             and sum(len(r["rows"]) for r in records)<=policy.max_diagnostic_positions
             and sum(r["physical_ticks"] for r in records)<=policy.max_physical_ticks,
             "Diagnostic atlas exceeds declared bounds")
    atlas=analyze_context_atlas(records,routes=routes,include_pairs=include_pairs)
    _require(atlas["source"]["tokenizer_sha256"]==corpus.manifest["tokenizer_sha256"],
             "Atlas tokenizer differs from pinned corpus")
    baseline={}
    for receipt in records:
        key=receipt["case_id"]
        _require(receipt["split"]=="train" and key in train,"Only exact train diagnostic records may steer education")
        r=train[key]
        _require(receipt["family_id"]==r.component_id
                 and receipt["case_sha256"]==_digest(vars(_case(r)))
                 and receipt["stimulus_sha256"]==_digest(r.raw.prompt_ids)
                 and tuple(row["target"] for row in receipt["rows"])==r.teacher.answer_ids+(tc.EOS_ID,),
                 "Diagnostic corpus case, exact stimulus, targets or family mismatch")
        if not receipt["disabled"]:
            baseline[key]=receipt
    count=defaultdict(int)
    for key in baseline: count[train[key].component_id]+=1
    _require(max(count.values())<=policy.diagnostic_per_family,"Diagnostic family cap exceeded")
    return train,atlas,baseline


def _family_deficit(family, baseline, train, policy):
    base=family["arms"][0]
    content,eos=base["content"],base["eos"]
    keys=sorted(k for k in baseline if train[k].component_id==family["family_id"])
    reasons=[]
    if any(not _unambiguous(train[k]) for k in keys): reasons.append("ambiguous_acceptable_responses")
    if content["eventful"]<content["attempts"]: reasons.append("content_event_coverage_gap")
    if eos["eventful"]<eos["attempts"]: reasons.append("eos_event_coverage_gap")
    if content["eventful"]>content["correct"]: reasons.append("observed_content_error")
    if eos["eventful"]>eos["correct"]: reasons.append("observed_canonical_eos_error")
    if content["conditional_nll"] is not None and content["conditional_nll"]>policy.high_content_nll:
        reasons.append("observed_content_nll")
    if eos["conditional_nll"] is not None and eos["conditional_nll"]>policy.high_eos_nll:
        reasons.append("observed_canonical_eos_nll")
    blocked=any(x in reasons for x in ("ambiguous_acceptable_responses","content_event_coverage_gap","eos_event_coverage_gap"))
    # Route interventions are descriptive evidence, not proof of a fault in
    # an individual module (TDR and episodic ablations affect downstream paths).
    route_effects=[]
    for arm in family["arms"]:
        if len(arm["disabled"])!=1:continue
        route_effects.append({"route":arm["disabled"][0],
                              "content":arm["content"]["vs_baseline"],"eos":arm["eos"]["vs_baseline"]})
    action=("DIAGNOSE_COVERAGE_OR_LABELS" if blocked else
            "PRACTICE_SUPPORTED_DEFICIT" if reasons else "NO_MEASURED_DEFICIT")
    return {"component_id":family["family_id"],"diagnostic_keys":keys,
            "action":action,"reasons":reasons,"content":content,"eos":eos,
            "route_effects":route_effects,"physical_ticks":base["physical_ticks"]}


def _candidate(r, deficit):
    c,e=deficit["content"],deficit["eos"]
    # Deterministic bounded features built from train observations, NEVER
    # extra input to the native model or detached trainer's afferents.
    cn,en=c["conditional_nll"],e["conditional_nll"]
    observed_error=1.-c["conditional_top1"]
    eos_error=1.-e["conditional_top1"]
    confidence_risk=cn/(1.+cn)
    eos_risk=en/(1.+en)
    hints=[]
    for route in deficit["route_effects"]:
        delta=route["content"]["paired_mean_delta_nll"]
        # Missing causal support gets a distinct availability component.
        hints.extend((0.,0.) if delta is None else (delta/(1.+abs(delta)),1.))
    feature=(1.,observed_error,eos_error,confidence_risk,eos_risk,*hints)
    return tc.CurriculumCandidate(r.key,r.component_id,tuple(deficit["reasons"]),
                                  feature,float(r.scored_positions),
                                  uncertainty=observed_error+eos_error+confidence_risk+eos_risk)


def build_education_plan(corpus, records, *, expected_corpus_sha256, routes=DEFAULT_ROUTES,
                         include_pairs=False, policy=EducationPolicy()):
    """Pure planning from internally consistent caller-supplied atlas receipts."""
    train,atlas,baseline=_validated_atlas(corpus,records,expected_corpus_sha256,routes,include_pairs,policy)
    deficits=[_family_deficit(f,baseline,train,policy) for f in atlas["families"]]
    eligible={d["component_id"]:d for d in deficits if d["action"]=="PRACTICE_SUPPORTED_DEFICIT"}
    groups=defaultdict(list)
    for r in sorted(train.values(),key=lambda r:r.key):
        if r.component_id in eligible and r.key not in baseline and _unambiguous(r):
            groups[r.component_id].append(r)
    pool=_round_robin(groups,policy.max_candidates)
    candidates=tuple(_candidate(r,eligible[r.component_id]) for r in pool)
    options={"budget":float(policy.fit_position_budget),"max_per_family":policy.max_per_family,
             "alpha":1.,"beta":0.,"gamma":1.,"delta":0.}
    selected,selection=tc.select_curriculum(candidates,**options) if candidates else ((),None)
    keys=tuple(c.key for c in selected)
    status=("READY_DETACHED_FIT" if keys else "NO_BUDGETED_TRAIN_TASKS" if candidates
            else "NO_UNPROBED_TRAIN_TASKS" if eligible else "NO_SUPPORTED_LEARNING_DEFICIT")
    report={"schema":"ziwago.self_education_plan.v1","status":status,
            "evidence_kind":"caller_supplied_records","corpus_records_sha256":expected_corpus_sha256,
            "atlas_records_sha256":atlas["records_sha256"],"source":atlas["source"],"policy":asdict(policy),
            "diagnostic_keys":sorted(baseline),"diagnosed_families":len(deficits),
            "unassessed_train_families":len({r.component_id for r in train.values()})-len(deficits),
            "family_deficits":deficits,"neurotrust_hypotheses":neurotrust_screen(atlas),
            "candidate_pool_count":len(candidates),"eligible_unprobed_count":sum(len(v) for v in groups.values()),
            "selected_keys":list(keys),"selected_positions":sum(train[k].scored_positions for k in keys),
            "selection":selection,"reserve_evaluated":False,"development_used_for_selection":False,
            "gate_installed":False,"release_permitted":False}
    return {"report":report,"curriculum":{"candidates":candidates,"options":options} if keys else None}


def review_education_feedback(corpus,before,after,*,expected_corpus_sha256,routes=DEFAULT_ROUTES,
                              include_pairs=False,policy=EducationPolicy()):
    """Matched train-only re-observation; difference is descriptive across anchors.

    Does not attribute changes to learning, establish retention, or admit any
    candidate. Both inputs must be newly captured by the experiment operator.
    """
    _,a,base=_validated_atlas(corpus,before,expected_corpus_sha256,routes,include_pairs,policy)
    train,b,next_base=_validated_atlas(corpus,after,expected_corpus_sha256,routes,include_pairs,policy)
    _require(set(base)==set(next_base) and all(a["source"][k]==b["source"][k]
             for k in ("runtime_source_sha256","tokenizer_sha256")),"Feedback requires matched train cases and runtime source")
    families=[]
    for family in sorted({train[k].component_id for k in base}):
        keys=sorted(k for k in base if train[k].component_id==family)
        row={"component_id":family,"case_count":len(keys),
             "before_ticks":sum(base[k]["physical_ticks"] for k in keys),
             "after_ticks":sum(next_base[k]["physical_ticks"] for k in keys)}
        for kind in ("content","eos"):
            old=[r for k in keys for r in base[k]["rows"] if r["kind"]==kind]
            new=[r for k in keys for r in next_base[k]["rows"] if r["kind"]==kind]
            row[kind]={"before":_stats(old),"after":_stats(new),"contrast":_contrast([old,new])}
        complete=all(row[k]["contrast"]["common_eventful"]==row[k]["before"]["attempts"]
                     for k in ("content","eos"))
        if not complete:
            recommendation="DIAGNOSE_EVENT_COVERAGE"
        else:
            regressed=any(row[k]["contrast"]["paired_mean_delta_nll"]>policy.feedback_nll_margin
                          or row[k]["after"]["correct"]<row[k]["before"]["correct"]
                          or row[k]["after"]["eventful_candidate_misses"]>row[k]["before"]["eventful_candidate_misses"]
                          for k in ("content","eos"))
            improved=any(row[k]["contrast"]["paired_mean_delta_nll"] < -policy.feedback_nll_margin
                         or row[k]["after"]["correct"]>row[k]["before"]["correct"]
                         for k in ("content","eos"))
            recommendation=("HOLD_AND_REVIEW_REGRESSION" if regressed else
                            "REASSESS_REMAINING_DEFICIT" if improved else "STOP_REPEAT_AND_REVIEW")
        row["next_action"]=recommendation
        families.append(row)
    return {"schema":"ziwago.self_education_feedback.v1","evidence_kind":"caller_supplied_records",
            "before_records_sha256":a["records_sha256"],"after_records_sha256":b["records_sha256"],
            "before_source":a["source"],"after_source":b["source"],"families":families,
            "feedback_nll_margin":policy.feedback_nll_margin,
            "learning_causality_verified":False,"retention_verified":False,"release_permitted":False}


def _fit_api():
    from ziwago.cortex.trace_first_trainer import TraceFitConfig, fit_trace_first
    from ziwago.organism.trainer_handoff import data_sha256
    return TraceFitConfig,fit_trace_first,data_sha256


def run_self_education_cycle(core,corpus,*,expected_corpus_sha256,anchor_path,anchor_receipt,
                             disposable=False,routes=DEFAULT_ROUTES,include_pairs=False,
                             diagnostic_keys=None,policy=EducationPolicy(),fit_config=None,
                             device="cpu"):
    """Actual exact-anchor diagnosis and optional one-epoch decoder-only proposal.

    Nothing is installed. No automatic fit from an offline plan. Time/tick
    caps are cooperative; use limited_run.py for hard external resource caps.
    """
    _require(disposable is True,"Explicit disposable Flat required")
    started=time.monotonic()
    routes=tuple(routes)
    train=_train_index(corpus,expected_corpus_sha256,policy)
    _require(core.tokenizer_sha256==corpus.manifest["tokenizer_sha256"] and core.eos_token_id==tc.EOS_ID,
             "Actual Flat tokenizer/EOS differs from corpus")
    if fit_config is not None:
        Config,fit,data_sha256=_fit_api()
        _require(type(fit_config) is Config,"Explicit TraceFitConfig required")
        fit_config.validate()
        _require(fit_config.scope=="decoder_only" and not fit_config.annotated_input and fit_config.epochs==1,
                 "Only one-epoch raw-text decoder-only detached fit is allowed in Wave43")
        _require(bool(corpus.shard("dev")),"Detached fit requires independent development data")
    keys=choose_diagnostic_keys(corpus,expected_corpus_sha256=expected_corpus_sha256,routes=routes,
                                include_pairs=include_pairs,policy=policy,keys=diagnostic_keys)
    _,assert_current=_anchor_api()
    assert_current(core,anchor_receipt)
    def remaining():
        seconds=policy.max_seconds-(time.monotonic()-started)
        _require(seconds>0,"Self-education time budget exhausted; no partial candidate")
        return seconds
    if not keys:
        remaining()
        return {"report":{"schema":"ziwago.self_education_cycle.v1","status":"NO_BUDGETED_DIAGNOSTIC_TASK",
                          "corpus_records_sha256":expected_corpus_sha256,"observations":0,
                          "source_restored":True,"reserve_evaluated":False,"release_permitted":False},
                "atlas":None,"plan":None,"fit":None,"candidate":None}
    atlas=capture_native_context_atlas(core,[_case(train[k]) for k in keys],anchor_path=anchor_path,
                anchor_receipt=anchor_receipt,disposable=True,routes=routes,include_pairs=include_pairs,
                max_cases=policy.max_diagnostic_cases,max_positions=policy.max_diagnostic_positions,
                max_physical_ticks=policy.max_physical_ticks,max_seconds=remaining())
    plan=build_education_plan(corpus,atlas["records"],expected_corpus_sha256=expected_corpus_sha256,
                             routes=routes,include_pairs=include_pairs,policy=policy)
    p=plan["report"]
    anchor=anchor_receipt["anchor"]
    _require(set(p["diagnostic_keys"])==set(keys) and atlas["report"]["records_sha256"]==p["atlas_records_sha256"]
             and atlas["report"]["evidence_kind"]=="native_teacher_forced_rollback_verified"
             and atlas["report"]["source_restored"] is True
             and p["source"]["anchor_sha256"]==anchor["runtime_sha256"]
             and p["source"]["runtime_source_sha256"]==anchor["runtime_source_sha256"],
             "Native diagnostic provenance differs from exact requested anchor")
    p["evidence_kind"]="native_teacher_forced_rollback_verified"
    result={"report":{"schema":"ziwago.self_education_cycle.v1","status":p["status"],
                      "plan_records_sha256":p["atlas_records_sha256"],"source_restored":True,
                      "physical_ticks_including_prefill":atlas["report"]["physical_ticks_including_prefill"],
                      "development_used_for_selection":False,"reserve_evaluated":False,
                      "gate_installed":False,"release_permitted":False},
            "atlas":atlas,"plan":p,"fit":None,"candidate":None}
    if p["selected_keys"] and fit_config is not None:
        # Match the compiled encodings to the actual recipient before handing
        # any selected task to the detached trainer (BPE cache rolls back).
        try:
            with core.evaluation_context():
                for key in p["selected_keys"]:
                    r=train[key]
                    _require(tuple(core.encode_text(r.raw.prompt))==r.raw.prompt_ids
                             and tuple(core.encode_text(r.response))==r.teacher.answer_ids,
                             "Selected task encoding drift")
        finally:
            assert_current(core,anchor_receipt)
        cfg=replace(fit_config,max_positions=min(fit_config.max_positions,p["selected_positions"]),
                    max_dev_positions=min(fit_config.max_dev_positions,policy.max_development_positions),
                    max_seconds=min(fit_config.max_seconds,remaining()))
        assert_current(core,anchor_receipt)
        try:
            original,candidate,fit_report=fit(core,corpus,anchor_path=anchor_path,anchor_receipt=anchor_receipt,
                                            config=cfg,device=device,curriculum=plan["curriculum"])
        except RuntimeError as exc:
            # Explicit existing trainer abstention, not an accepted zero-update
            # fit. Unexpected exceptions still fail closed.
            if str(exc)!="No learning-bearing update":
                raise
            original=candidate=fit_report=None
        finally:
            assert_current(core,anchor_receipt)
        if fit_report is None:
            result["report"]["status"]="DETACHED_FIT_NO_LEARNING_UPDATE"
            result["report"]["effective_fit_config"]=asdict(cfg)
            result["report"]["fit_reason"]="No learning-bearing update"
            result["report"]["native_reassessment_required"]=False
            remaining()
            result["report"]["elapsed_seconds"]=time.monotonic()-started
            return result
        _require(fit_report["status"]=="NOT_ACCEPTED" and fit_report["scope"]=="decoder_only"
                 and fit_report["input_mode"]=="raw_text_only"
                 and fit_report["actual_native_ticks"]==0 and fit_report["reserve_evaluated"] is False
                 and fit_report["retention_tested"] is False and fit_report["assimilation_claimed"] is False
                 and fit_report["original_runtime_sha256"]==anchor["runtime_sha256"]
                 and fit_report["corpus_records_sha256"]==expected_corpus_sha256
                 and fit_report["curriculum"]["selected_records"]==len(p["selected_keys"])
                 and fit_report["curriculum"]["selected_keys_sha256"]==data_sha256(p["selected_keys"])
                 and 0<fit_report["accepted_eventful_positions"]<=fit_report["attempted_positions"]<=cfg.max_positions
                 and fit_report["updates"]>0
                 and set(fit_report["changed_slots"])<= {"decoder_sll"}
                 and original["original"]["runtime_sha256"]==anchor["runtime_sha256"]
                 and candidate["original"]==original["original"]
                 and candidate["source_export_sha256"]==original["export_sha256"],
                 "Detached fit breached curriculum/source/release contract")
        result["fit"]=fit_report
        if fit_report["changed_slots"]:
            result.update(candidate=candidate,original_export=original)
            result["report"]["status"]="DETACHED_CANDIDATE_NOT_ACCEPTED"
        else:
            result["report"]["status"]="DETACHED_FIT_NO_CHANGED_SLOT"
        result["report"]["effective_fit_config"]=asdict(cfg)
    assert_current(core,anchor_receipt)
    remaining()
    result["report"]["elapsed_seconds"]=time.monotonic()-started
    result["report"]["native_reassessment_required"]=result["candidate"] is not None
    return result
