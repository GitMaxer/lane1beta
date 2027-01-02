"""Reproducible bounded extraction benchmark against exact pinned HKB Ultimate.

Run with an independently obtained read-only a262b357b/hkb/core.py:
    python -m ...goa_yellow.benchmark_extraction --hkb-core /path/core.py
The benchmark does not download, modify, or store the HKB module in GOA.
"""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from .extraction import (ExtractionBudget, GraphRequest, extract_view,
                         verify_current_view)


PINNED_CORE_SHA256 = "68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998"


def load_core(path):
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != PINNED_CORE_SHA256:
        raise ValueError("unexpected HKB Ultimate core.py bytes")
    spec = importlib.util.spec_from_file_location("_goa_benchmark_hkb_core", path)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    return core


def fixture(core, unrelated):
    entities = {f"node{i}": f"T{i}" for i in range(8)}
    entities["end"] = "T0"
    roles = tuple(core.Role(f"{prefix}{i}", f"T{i}", f"T{(i+1)%8}")
                  for i in range(8) for prefix in ("route", "side"))
    facts = [core.Fact(f"chain{i}", "ctx", f"node{i}", f"route{i}",
                       f"node{i+1}" if i < 7 else "end", f"src{i}")
             for i in range(8)]
    for i in range(unrelated):
        subject = f"unrelated{i}"
        entities[subject] = "T0"
        facts.append(core.Fact(f"noise{i}", "other", subject,
                               "route0", "node1", "noise-source"))
    return core.Map(entities, roles, tuple(facts))


def benchmark(core, unrelated, repeats):
    build_start = perf_counter_ns()
    world = fixture(core, unrelated)
    build_ms = (perf_counter_ns() - build_start) / 1e6
    request = GraphRequest("bench-owner", world.version, "ctx",
                           tuple(r.name for r in world.roles), depth=8,
                           subjects=("node0",),
                           expected_scope_version=world.scope_versions["ctx"])
    budget = ExtractionBudget(max_role_checks=256)
    static_req = replace(request, domain_dispatch=False)
    timings = {"dispatch": [], "static_typed_scan": []}
    for i in range(repeats):
        order = (("dispatch", request), ("static_typed_scan", static_req))
        for name, q in order if i % 2 == 0 else reversed(order):
            start = perf_counter_ns()
            v = extract_view(world, q, budget, owner="bench-owner")
            timings[name].append((perf_counter_ns() - start) / 1e6)
    dynamic = extract_view(world, request, budget, owner="bench-owner")
    static = extract_view(world, static_req, budget, owner="bench-owner")
    assert dynamic.complete and static.complete
    assert (dynamic.edges, dynamic.slots) == (static.edges, static.slots)
    assert len(dynamic.edges) == 8 and len(dynamic.slots) == 16
    assert verify_current_view(world, dynamic, budget, owner="bench-owner").ok
    assert verify_current_view(world, static, budget, owner="bench-owner").ok
    matched = replace(budget, max_role_checks=16)
    dmatch = extract_view(world, request, matched, owner="bench-owner")
    smatch = extract_view(world, static_req, matched, owner="bench-owner")
    assert dmatch.complete and not smatch.complete
    assert verify_current_view(world, dmatch, matched, owner="bench-owner").ok
    assert verify_current_view(world, smatch, matched, owner="bench-owner").ok
    # More demanding pooled control: both can trade schema, dispatch, seed,
    # role, lookup and row units against one equal cap.
    pooled_cap = dynamic.cost.work_units
    pooled = replace(budget, max_work_units=pooled_cap)
    dpool = extract_view(world, request, pooled, owner="bench-owner")
    spool = extract_view(world, static_req, pooled, owner="bench-owner")
    assert dpool.complete and not spool.complete
    assert dpool.cost.work_units == pooled_cap and spool.cost.work_units <= pooled_cap
    assert verify_current_view(world, dpool, budget, owner="bench-owner").ok
    assert verify_current_view(world, spool, budget, owner="bench-owner").ok
    expected = {f"chain{i}" for i in range(8)}
    return {"total_hkb_facts": len(world.facts), "unrelated_hkb_facts": unrelated,
            "map_build_ms_not_extraction": build_ms, "repeats_per_arm": repeats,
            "equal_graph_unconstrained": True,
            "dispatch_cost": asdict(dynamic.cost), "static_cost": asdict(static.cost),
            "dispatch_work_units": dynamic.cost.work_units,
            "static_work_units": static.cost.work_units,
            "pooled_work_cap": pooled_cap,
            "pooled_dispatch": {"complete": dpool.complete,
                                "exact_chain_fact_recall": len(expected & {e.id for e in dpool.edges}),
                                "closed_slots": len(dpool.slots),
                                "actual_work_units": dpool.cost.work_units,
                                "cost": asdict(dpool.cost)},
            "pooled_static": {"complete": spool.complete,
                              "exact_chain_fact_recall": len(expected & {e.id for e in spool.edges}),
                              "closed_slots": len(spool.slots),
                              "actual_work_units": spool.cost.work_units,
                              "cost": asdict(spool.cost)},
            "median_extraction_ms": {k: median(v) for k,v in timings.items()},
            "matched_role_check_budget": 16,
            "matched_dispatch": {"complete": dmatch.complete,
                                 "exact_chain_fact_recall": len(expected & {e.id for e in dmatch.edges}),
                                 "closed_slots": len(dmatch.slots), "cost": asdict(dmatch.cost)},
            "matched_static": {"complete": smatch.complete,
                               "exact_chain_fact_recall": len(expected & {e.id for e in smatch.edges}),
                               "closed_slots": len(smatch.slots), "cost": asdict(smatch.cost)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core", required=True)
    parser.add_argument("--unrelated", type=int, nargs="+", default=[0, 1000, 20000])
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if any(n < 0 for n in args.unrelated) or args.repeats < 1:
        parser.error("nonnegative sizes and positive repeats required")
    core = load_core(args.hkb_core)
    result = {"scope": "detached exact external HKB Ultimate Map, not native spikes",
              "hkb_core_sha256": PINNED_CORE_SHA256,
              "counter_definition": "Pooled logical work units: role checks, schema reads, dispatch entries, seed reads, lookups, rows, ranking checks and explicit 64D coordinate units. Zero navigation work on direct fixture. Not CPU FLOPs or physical energy.",
              "baseline": "same indexed HKB lookups, unfiltered role loop with type guard",
              "limits": "8-hop typed chain, not generic reasoning/route-learner efficacy; no physical cost claim",
              "rows": [benchmark(core, n, args.repeats) for n in args.unrelated]}
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json:
        args.json.write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
