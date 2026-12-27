"""Wave41: paired native route interventions, not a decoder or live gate.

The pure analyzer can inspect caller-supplied records without importing torch.
Only capture_native_context_atlas runs the existing Flat measurement seam.
No output constitutes a knowledge-release or production-generation verdict.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from statistics import mean
import time

# These are total native route interventions, not independent source gains.
ROUTES = {
    "readout": ("readout_basal", "readout_core", "readout_swr", "readout_bank"),
    "episodic": ("hippo_pool",),
    "tdr": (),  # use_tdr=False also changes the candidate-addressing route
    "ca3": ("ca3",),
    "syntax": ("ba44",),
}
DEFAULT_ROUTES = ("readout", "episodic", "tdr", "ca3")
PROTOCOL = "wave41.native_teacher_forced_route_ablation.v1"


@dataclass(frozen=True)
class ContextCase:
    case_id: str
    family_id: str
    prompt: str
    reference: str
    split: str  # explicit train or development; no untouched reserve


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _int(x):
    return type(x) is int and x >= 0


def _name(x):
    return isinstance(x, str) and bool(x.strip())


def intervention_arms(routes=DEFAULT_ROUTES, *, include_pairs=True):
    routes = tuple(routes)
    _require(routes and all(r in ROUTES for r in routes)
             and len(set(routes)) == len(routes) and type(include_pairs) is bool,
             "Invalid or duplicate intervention routes")
    return ((), *((r,) for r in routes),
            *(combinations(routes, 2) if include_pairs else ()))


def intervention_arguments(disabled):
    """Translate a selected route set into existing, public Flat probe arguments."""
    disabled = tuple(disabled)
    _require(len(set(disabled)) == len(disabled) and all(r in ROUTES for r in disabled),
             "Unknown or duplicate intervention")
    return {"ablation": {flag: True for r in disabled for flag in ROUTES[r]},
            "use_tdr": "tdr" not in disabled}


def _validate_record(record, *, protocol=PROTOCOL):
    for key in ("case_id", "family_id"):
        _require(_name(record[key]), "Missing case/family identity")
    _require(record["split"] in ("train", "development"), "Reserve is forbidden")
    for key in ("case_sha256", "stimulus_sha256", "anchor_sha256", "runtime_source_sha256",
                "tokenizer_sha256", "restored_sha256"):
        _require(_sha(record[key]), "Invalid digest: " + key)
    _require(record["anchor_sha256"] == record["restored_sha256"],
             "Source restoration mismatch")
    _require(record["protocol"] == protocol, "Incompatible measurement protocol")
    start, ticks, rows = record["start_tick"], record["physical_ticks"], record["rows"]
    _require(_int(start) and _int(ticks) and ticks > 0 and len(rows) >= 2,
             "Incomplete physical/content/EOS receipt")
    previous = None
    for i, row in enumerate(rows):
        _require(row["position"] == i and _int(row["position"]) and
                 _int(row["target"]) and row["kind"] == ("eos" if i == len(rows)-1 else "content"),
                 "Unaligned content/EOS target position")
        _require(type(row["eventful"]) is bool and type(row["candidate_miss"]) is bool
                 and _name(row["status"]), "Missing decision evidence")
        if row["eventful"]:
            _require(row["status"] == "scored" and type(row["correct"]) is bool and
                     type(row["nll"]) in (int, float) and math.isfinite(row["nll"])
                     and row["nll"] >= 0 and not (row["candidate_miss"] and row["correct"]),
                     "Invalid scored decision")
        else:
            _require(row["status"] != "scored" and row["correct"] is None and row["nll"] is None,
                     "Eventless decisions must not invent a score")
        frames = row["ticks"]
        _require(bool(frames) and all(_int(t) for t in frames) and
                 (previous is None or frames[0] == previous + 1) and frames[0] > start and
                 all(b == a+1 for a, b in zip(frames, frames[1:])),
                 "Broken native physical chronology")
        previous = frames[-1]
    _require(previous == start + ticks, "Incomplete final physical tick")
    _require(all(r["target"] != rows[-1]["target"] for r in rows[:-1]),
             "Content reference contains EOS")


def _mean(values):
    return mean(values) if values else None


def _stats(rows):
    observed = [r for r in rows if r["eventful"]]
    correct = sum(r["correct"] for r in observed)
    return {"attempts": len(rows), "eventful": len(observed), "correct": correct,
            "coverage": len(observed)/len(rows),
            "correct_per_attempt": correct/len(rows),
            "conditional_top1": correct/len(observed) if observed else None,
            "conditional_nll": _mean([r["nll"] for r in observed]),
            "eventful_candidate_misses": sum(r["candidate_miss"] for r in observed)}


def _contrast(groups):
    """groups contain aligned rows, baseline then one arm (or A,B,AB)."""
    base, last = groups[0], groups[-1]
    complete = [rs for rs in zip(*groups) if all(r["eventful"] for r in rs)]
    if len(groups) == 2:
        deltas = [b["nll"]-a["nll"] for a, b in complete]
    else:
        deltas = [ab["nll"]-a["nll"]-b["nll"]+z["nll"] for z, a, b, ab in complete]
    return {"common_eventful": len(complete), "paired_mean_delta_nll": _mean(deltas),
            "lost_events_vs_baseline": sum(a["eventful"] and not b["eventful"] for a, b in zip(base,last)),
            "gained_events_vs_baseline": sum(not a["eventful"] and b["eventful"] for a, b in zip(base,last)),
            "correct_per_attempt_delta_vs_baseline":
                _stats(last)["correct_per_attempt"]-_stats(base)["correct_per_attempt"]}


def analyze_context_atlas(records, *, routes=DEFAULT_ROUTES, include_pairs=True):
    """Reject partial/misaligned experiments, preserve coverage and EOS separately.

    Positive single-arm delta means disabling the route raised observed NLL.
    Pair interaction uses only positions eventful in all four arms.
    Offline input identity is checked for consistency, not authenticated.
    """
    arms = intervention_arms(routes, include_pairs=include_pairs)
    records = list(records)
    _require(bool(records), "Empty atlas")
    by_case, family_splits, stimulus_families = {}, {}, {}
    identity_keys = ("case_sha256", "stimulus_sha256", "family_id", "split", "start_tick")
    source_keys = ("anchor_sha256", "runtime_source_sha256", "tokenizer_sha256", "start_tick")
    for r in records:
        _validate_record(r)
        _require(all(r[k] == records[0][k] for k in source_keys), "Mixed source anchors")
        arm = tuple(r["disabled"])
        _require(arm in arms, "Unexpected intervention arm")
        existing_split = family_splits.setdefault(r["family_id"], r["split"])
        _require(existing_split == r["split"], "Family leakage across splits")
        _require(stimulus_families.setdefault(r["stimulus_sha256"],r["family_id"]) == r["family_id"],
                 "Identical native stimulus assigned to different families")
        group = by_case.setdefault(r["case_id"], {})
        _require(arm not in group, "Duplicate case/arm")
        group[arm] = r
    for group in by_case.values():
        _require(set(group) == set(arms), "Incomplete intervention factorial")
        base = group[()]
        target_sequence = [(r["kind"], r["target"]) for r in base["rows"]]
        for r in group.values():
            _require(all(r[k] == base[k] for k in identity_keys) and
                     [(t["kind"],t["target"]) for t in r["rows"]] == target_sequence,
                     "Target or case identity drift between arms")

    def summarize(cases):
        def rows(arm, kind):
            return [r for c in cases for r in by_case[c][arm]["rows"] if r["kind"] == kind]
        results = []
        for arm in arms:
            own = [by_case[c][arm] for c in cases]
            base = [by_case[c][()] for c in cases]
            result = {"disabled": list(arm), "physical_ticks": sum(r["physical_ticks"] for r in own),
                      "physical_ticks_delta": sum(a["physical_ticks"]-b["physical_ticks"] for a,b in zip(own,base)),
                      "equal_tick_schedule_cases": sum(
                          [r["ticks"] for r in a["rows"]] == [r["ticks"] for r in b["rows"]]
                          for a,b in zip(own,base))}
            for kind in ("content", "eos"):
                result[kind] = _stats(rows(arm,kind))
                if arm:
                    result[kind]["vs_baseline"] = _contrast([rows((),kind),rows(arm,kind)])
                if len(arm) == 2:
                    result[kind]["pair_interaction"] = _contrast(
                        [rows(a,kind) for a in ((),(arm[0],),(arm[1],),arm)])
            results.append(result)
        return results

    families = {}
    for case, group in by_case.items():
        families.setdefault(group[()]["family_id"], []).append(case)
    ordered = [by_case[c][a] for c in sorted(by_case) for a in arms]
    return {"schema": "ziwago.causal_context_atlas.v1", "protocol": PROTOCOL,
            "evidence_kind": "caller_supplied_records", "release_permitted": False,
            "production_route_parity_verified": False, "source": {k: records[0][k] for k in source_keys},
            "records_sha256": _digest(ordered), "case_count": len(by_case),
            "arm_count": len(arms), "overall": summarize(sorted(by_case)),
            "splits": [{"split": split, "case_count": len(cases), "arms": summarize(cases)}
                       for split in ("train", "development")
                       if (cases := sorted(c for c,g in by_case.items() if g[()]["split"] == split))],
            "families": [{"family_id": f, "split": family_splits[f],
                          "case_count": len(families[f]), "arms": summarize(sorted(families[f]))}
                         for f in sorted(families)]}


def neurotrust_screen(report, *, min_train_families=3, margin=0.01):
    """Conservative train-only hypothesis screen; never returns runtime gains.

    Require complete common-event coverage and consistent sign across families.
    Development results are not used in selection. EOS must be assessed
    separately before any subsequent gain experiment, not optimized here.
    """
    _require(report["schema"] == "ziwago.causal_context_atlas.v1" and
             type(min_train_families) is int and min_train_families >= 2 and
             type(margin) in (float,int) and math.isfinite(margin) and margin > 0,
             "Invalid screening policy")
    families = [f for f in report["families"] if f["split"] == "train"]
    out = []
    for arm in report["overall"]:
        if len(arm["disabled"]) != 1:
            continue
        evidence = []
        for family in families:
            r = next(a for a in family["arms"] if a["disabled"] == arm["disabled"])["content"]
            paired = r["vs_baseline"]
            if paired["common_eventful"] == r["attempts"]:
                evidence.append(paired["paired_mean_delta_nll"])
        status = "inconclusive"
        if len(evidence) == len(families) and len(evidence) >= min_train_families:
            if all(d >= margin for d in evidence):
                status = "retain_route_hypothesis"
            elif all(d <= -margin for d in evidence):
                status = "candidate_for_bounded_gain_experiment"
        out.append({"route": arm["disabled"][0], "status": status,
                    "train_families": len(families), "fully_paired_families": len(evidence),
                    "family_macro_delta_nll": _mean(evidence)})
    return {"schema": "ziwago.neurotrust_screen.v1", "status": "HYPOTHESIS_ONLY",
            "atlas_records_sha256": report["records_sha256"], "min_train_families": min_train_families,
            "margin": margin, "routes": out, "gate_applied": False, "release_permitted": False}


def _anchor_api():
    from ziwago.organism.trace_anchor import preflight_trace_anchor, _assert_current
    return preflight_trace_anchor, _assert_current


def _native_rows(result, answer, eos):
    _require(result.get("available") is True and result["termination"].get("available") is True,
             "Native measurement or EOS not available")
    content, term = result["token_rank_trace"], result["termination"]
    _require(tuple(r["gold_token_id"] for r in content) == answer and term["target_token"] == eos,
             "Native reference changed")
    rows = [{"position": r["position"], "target": r["gold_token_id"], "kind": "content",
             "eventful": r["mesh_event_available"], "status": r["decision_status"],
             "candidate_miss": not r["target_in_mesh_vocabulary"],
             "correct": r["correct_top1"], "nll": r["target_nll"], "ticks": r["physical_tick_ids"]}
            for r in content]
    rows.append({"position": term["position"], "target": term["target_token"], "kind": "eos",
                 "eventful": term["decision_available"], "status": term["decision_status"],
                 "candidate_miss": term["candidate_miss"], "correct": term["correct"],
                 "nll": term["target_nll"], "ticks": term["physical_tick_ids"]})
    return rows


def capture_native_context_atlas(core, cases, *, anchor_path, anchor_receipt,
                                 disposable=False, routes=DEFAULT_ROUTES, include_pairs=True,
                                 max_cases=8, max_positions=512, max_physical_ticks=8192,
                                 max_seconds=300.):
    """Run on an exclusively paused disposable Flat recipient, never the master.

    Budgets count ALL arms including EOS/prefill. Time/tick caps are cooperative
    between arms; use the repository's limited runner for external hard limits.
    Refuse partial output; check exact runtime restoration even on exceptions.
    """
    _require(disposable is True, "Explicit disposable recipient required")
    _require(all(type(b) is int and b > 0 for b in (max_cases,max_positions,max_physical_ticks))
             and type(max_seconds) in (int,float) and math.isfinite(max_seconds) and max_seconds > 0,
             "Invalid capture budget")
    arms = intervention_arms(routes, include_pairs=include_pairs)
    routes = tuple(a[0] for a in arms if len(a) == 1)
    cases = tuple(cases)
    _require(0 < len(cases) <= max_cases and all(type(c) is ContextCase and
             all(_name(x) for x in (c.case_id,c.family_id,c.prompt,c.reference)) and
             c.split in ("train","development") for c in cases)
             and len({c.case_id for c in cases}) == len(cases), "Invalid or excess cases")
    family_splits = {}
    for c in cases:
        _require(family_splits.setdefault(c.family_id,c.split) == c.split, "Family leakage across splits")
    started = time.monotonic()
    def check_time():
        if time.monotonic()-started >= max_seconds:
            raise TimeoutError("Atlas time budget exhausted; no partial report")
    preflight, assert_current = _anchor_api()
    proof = preflight(core,anchor_path,anchor_receipt)
    anchor = anchor_receipt["anchor"]
    _require(proof["status"] == "EXACT_ANCHOR_VERIFIED" and proof["anchor"] == anchor
             and proof["restore_verified"] is True and proof["original_restored"] is True,
             "Exact preflight required")
    registered = core.spiking_language_loop.token_to_col
    eos = core.eos_token_id
    _require(core.life.cfg.language_full_window and _int(eos) and eos in registered,
             "Complete native language windows and registered EOS required")
    prepared, stimulus_families = [], {}
    try:
        # BPE cache is runtime state; encoding must also roll back.
        with core.evaluation_context():
            for case in cases:
                answer = tuple(core.encode_text(case.reference))
                stimulus = _digest(tuple(core.encode_text(case.prompt)))
                _require(stimulus_families.setdefault(stimulus,case.family_id) == case.family_id,
                         "Identical native stimulus assigned to different families")
                _require(answer and len(answer) < core.dendritic_plateau_readout.max_pos
                         and eos not in answer and all(t in registered for t in answer),
                         "Complete registered response with EOS room required")
                prepared.append((case,answer,stimulus))
    finally:
        assert_current(core,anchor_receipt)
    _require(len(arms)*sum(len(a)+1 for _,a,_ in prepared) <= max_positions,
             "All-arm position budget exceeded")
    used_ticks, records = 0, []
    for case, answer, stimulus in prepared:
        for arm in arms:
            check_time()
            assert_current(core,anchor_receipt)
            kwargs = intervention_arguments(arm)
            try:
                result = core.teacher_forced_likelihood(case.prompt,case.reference,
                                                        native_trace_diagnostics=True,**kwargs)
            finally:
                assert_current(core,anchor_receipt)
            _require(result.get("start_physical_tick") == anchor["physical_tick"]
                     and result.get("ablation") == kwargs["ablation"]
                     and result.get("use_tdr") is kwargs["use_tdr"], "Native arm or anchor mismatch")
            r = {"case_id": case.case_id, "family_id": case.family_id, "split": case.split,
                 "case_sha256": _digest(vars(case)), "stimulus_sha256": stimulus, "protocol": PROTOCOL,
                 "anchor_sha256": anchor["runtime_sha256"], "restored_sha256": anchor["runtime_sha256"],
                 "runtime_source_sha256": anchor["runtime_source_sha256"],
                 "tokenizer_sha256": anchor["tokenizer_sha256"], "disabled": list(arm),
                 "start_tick": result["start_physical_tick"], "physical_ticks": result["measured_physical_ticks"],
                 "rows": _native_rows(result,answer,eos)}
            _validate_record(r)
            used_ticks += r["physical_ticks"]
            _require(used_ticks <= max_physical_ticks, "Physical tick budget exceeded; no partial report")
            records.append(r)
            check_time()
    report = analyze_context_atlas(records,routes=routes,include_pairs=include_pairs)
    assert_current(core,anchor_receipt)
    check_time()
    report.update(evidence_kind="native_teacher_forced_rollback_verified",
                  physical_ticks_including_prefill=used_ticks, source_restored=True,
                  anchor_file_sha256=proof["file_sha256"], elapsed_seconds=time.monotonic()-started)
    return {"report": report, "records": records, "neurotrust": neurotrust_screen(report)}
