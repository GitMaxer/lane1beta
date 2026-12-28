#!/usr/bin/env python3
"""Aggregate completed private snapshot codec trial JSONL files.

No source or state changes. Bracketed stock comparisons use the lower (faster)
of the two observed stock times for each identical prompt. A timing gate here
is only an observed small-panel screen, never a runtime admission.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def median(values):
    return statistics.median(values)


def read_run(path, label):
    content = path.read_bytes()
    rows = [json.loads(row) for row in content.splitlines()]
    if not rows or rows[0].get("stage") != "start":
        raise ValueError(f"{label}: missing start")
    start = rows[0]
    terminal = rows[-1]
    trials = [r for r in rows if r.get("stage") == "trial"]
    complete = terminal.get("stage") == "terminal" and terminal.get("status") == "complete"
    if (not trials or not complete or not terminal.get("exact_restore")
            or any(not r.get("exact_restore") or r["raw_before_sha"] != r["raw_after_sha"]
                   or r["raw_before_sha"] != start["initial_sha"] for r in trials)
            or [r["index"] for r in trials] != list(range(len(trials)))
            or [r["case_key"] for r in trials] !=
               [start["panel"][i % len(start["panel"])] for i in range(len(trials))]):
        raise ValueError(f"{label}: incomplete or invalid exact native receipts")
    for trial in trials:
        evidence = trial["native_result"]["token_evidence_trace"]
        if (len(evidence) != trial["observed_positions"]
                or sum(row["mesh_event_available"] for row in evidence) != trial["eventful_positions"]
                or any(row["candidate_count"] != start["vocabulary_count"]
                       or row["learned_vocabulary_count"] != start["vocabulary_count"]
                       for row in evidence)):
            raise ValueError(f"{label}: actual per-position vocabulary/event evidence differs")
    return {"start": start, "terminal": terminal, "trials": trials,
            "micro": [r for r in rows if r.get("stage") == "micro"],
            "sha256": hashlib.sha256(content).hexdigest()}


def same_panel(a, b):
    fields = ("seed", "geometry", "assets", "vocabulary_count", "vocabulary_sha256",
              "projected_initial_sha", "panel", "source_files", "cutoff")
    return all(a["start"][k] == b["start"][k] for k in fields) and (
        a["start"]["source"]["runtime_source_sha256"]
        == b["start"]["source"]["runtime_source_sha256"])


def parity(a, b):
    fields = ("index", "case_key", "result_sha", "projected_post_sha",
              "native_ticks", "eventful_positions", "observed_positions")
    if not same_panel(a, b) or len(a["trials"]) != len(b["trials"]):
        raise ValueError("unmatched source, panel or vocabulary")
    return [all(x[k] == y[k] for k in fields) for x,y in zip(a["trials"], b["trials"])]


def summarize(run, reference, repeat_reference=None):
    trial = run["trials"]
    warm = [r for r in trial if r["cache_phase"]=="warm"]
    refwarm = [r for r in reference["trials"] if r["cache_phase"]=="warm"]
    if not warm:
        raise ValueError("missing warm trials")
    repeats = ([r for r in repeat_reference["trials"] if r["cache_phase"]=="warm"]
               if repeat_reference is not None else None)
    matched = parity(run, reference)
    refmatched = parity(reference, repeat_reference) if repeat_reference is not None else None
    peak = max(r["absolute_peak_rss_bytes"] for r in trial)
    sample_peak = max(r["rss_sample_peak_bytes"] for r in trial)
    pair_eval = [r["eval_s"]/c["eval_s"] for r,c in zip(refwarm,warm)]
    pair_receipt = [r["eval_plus_receipt_s"]/c["eval_plus_receipt_s"]
                    for r,c in zip(refwarm,warm)]
    result = {
        "arm":run["start"]["arm"], "sha256":run["sha256"],
        "trial_count":len(trial), "exact_restore":len(trial),
        "parity_vs_first_stock":sum(matched), "parity_denominator":len(matched),
        "native_eventful":sum(r["eventful_positions"] for r in trial),
        "native_observed":sum(r["observed_positions"] for r in trial),
        "cold_eval_s":trial[0]["eval_s"], "cold_eval_plus_receipt_s":trial[0]["eval_plus_receipt_s"],
        "warm_eval_median_s":median([r["eval_s"] for r in warm]),
        "warm_eval_plus_receipt_median_s":median([r["eval_plus_receipt_s"] for r in warm]),
        "warm_codec_s_median":median([r["codec"]["pack_s"]+r["codec"]["unpack_s"] for r in warm]),
        "warm_payload_bytes_median":median([r["codec"]["payload_bytes"] for r in warm]),
        "warm_pack_raw_bytes_median":median([r["codec"]["raw_bytes"] for r in warm]),
        "absolute_peak_rss_bytes":peak, "sample_peak_rss_bytes":sample_peak,
        "pair_warm_eval_speedup_vs_first_stock":pair_eval,
        "pair_warm_receipt_speedup_vs_first_stock":pair_receipt,
        "raw_budget_peak_reserved_bytes":max((r["raw_budget"]["peak_reserved_payload_bytes"]
                    if r["raw_budget"] else 0 for r in trial)),
        "small_panel_timing_gate":None,
        "admitted":False,
    }
    if repeats is not None:
        # Strict observed screen: all warm pairs beat each of the bracketing
        # stock times by >=10%, without increasing either peak measure. A
        # whole-workflow speedup also requires the receipt-inclusive clock.
        refpeak=min(max(r["absolute_peak_rss_bytes"] for r in reference["trials"]),
                    max(r["absolute_peak_rss_bytes"] for r in repeat_reference["trials"]))
        refsample=min(max(r["rss_sample_peak_bytes"] for r in reference["trials"]),
                      max(r["rss_sample_peak_bytes"] for r in repeat_reference["trials"]))
        eval_ref=[min(a["eval_s"],b["eval_s"]) for a,b in zip(refwarm,repeats)]
        receipt_ref=[min(a["eval_plus_receipt_s"],b["eval_plus_receipt_s"])
                     for a,b in zip(refwarm,repeats)]
        eval_reduction=[1-c["eval_s"]/r for c,r in zip(warm,eval_ref)]
        receipt_reduction=[1-c["eval_plus_receipt_s"]/r for c,r in zip(warm,receipt_ref)]
        memory_ok=peak<=refpeak and sample_peak<=refsample
        result.update(
            paired_warm_eval_fractional_reduction_vs_faster_stock=eval_reduction,
            paired_warm_receipt_fractional_reduction_vs_faster_stock=receipt_reduction,
            small_panel_memory_gate=memory_ok,
            small_panel_timing_gate=all(matched) and all(refmatched)
                and memory_ok and min(eval_reduction)>=.1,
            small_panel_workflow_gate=all(matched) and all(refmatched)
                and memory_ok and min(eval_reduction)>=.1 and min(receipt_reduction)>=.1,
        )
    return result


def aggregate(runs):
    groups={}
    for label,run in runs.items():
        key=str(run["start"]["vocabulary_count"])
        groups.setdefault(key,{})[label]=run
    output={}
    for key,group in groups.items():
        stocks=[(label,run) for label,run in group.items() if run["start"]["arm"]=="stock"]
        if len(stocks)!=2:
            raise ValueError("need exactly two bracket stock runs per vocabulary")
        (_, first),(_,second)=stocks
        if not all(parity(first,second)):
            raise ValueError("stock bracket native parity differs")
        micro=[]
        for run in group.values():
            if run["micro"]:
                micro.extend(run["micro"])
        codec_rows={}
        for row in micro:
            codec_rows.setdefault(row["codec"],[]).append(row)
        output[key]={
            "runs":{label:summarize(run,first,second) for label,run in group.items()},
            "micro":{codec:{
                "samples":len(rows), "raw_bytes":sum(x["raw_bytes"] for x in rows),
                "payload_bytes":sum(x["payload_bytes"] for x in rows),
                "encode_s":sum(x["encode_s"] for x in rows),
                "decode_s":sum(x["decode_s"] for x in rows),
                "exact":sum(x["exact"] for x in rows),
            } for codec,rows in codec_rows.items()},
        }
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="append", required=True, help="label=/path/to/trial.jsonl (chronological order)")
    args=p.parse_args()
    runs={}
    for item in args.run:
        label,path=item.split("=",1)
        if not label or label in runs:
            raise ValueError("duplicate or empty run label")
        runs[label]=read_run(Path(path),label)
    print(json.dumps(aggregate(runs),indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
