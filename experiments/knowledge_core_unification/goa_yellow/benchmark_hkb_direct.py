"""Actual HKB direct-law operator as an honest strong baseline.

The direct facade caps visible Map/row/trace-validation work only. Its
internal upstream proof work is not metered. GOA pooled logical work and
direct visible work are not equivalent CPU budgets. Wall times are observed
local medians, not physical energy or a deployment speed guarantee.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import (KINDS, OWNER,SCOPE,make_fixture,one_shot,
                                        oracle_class)
from .hkb_direct import DirectBudget,bind_hkb_read,direct_hkb_read
from .path_extraction import PathSpec


CAPS=(16,32,64,128,256,512)
EXTRA=("supported","dependent_match","collision")


def fixture(core,kind,seed):
    if kind not in EXTRA:
        return make_fixture(core,kind,seed)
    world,laws,query,p=make_fixture(core,"homogeneous",seed)
    trace=core.inspect(world,laws[0],SCOPE,query.subject)[0]
    target=trace.expected
    assert target is not None
    if kind=="collision":
        target=next(n for n in world.entities if n!=target and n!=query.subject)
    source=trace.premises[0].source if kind=="dependent_match" else "new-independent-group"
    fact=core.Fact("direct-head-witness",SCOPE,query.subject,"h",target,source)
    world=world.revise(add=(fact,))
    laws=tuple(replace(l,fit_versions=((SCOPE,world.scope_versions[SCOPE]),)) for l in laws)
    p=replace(p,generation=world.version,expected_scope_version=world.scope_versions[SCOPE],
              paths=tuple(PathSpec.from_hkb(l) for l in laws))
    return world,laws,query,p


def read(binding,world,laws,subject,budget):
    return direct_hkb_read(binding,world,laws,SCOPE,subject,budget,owner=OWNER,
                           generation=world.version,
                           expected_scope_version=world.scope_versions[SCOPE])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--timing-repeats",type=int,default=24)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    if not 1<=args.seeds_per_kind<=100 or not 1<=args.timing_repeats<=1000:
        parser.error("bounded positive seed and timing repetitions required")
    core=load_core(args.hkb_core)
    binding=bind_hkb_read(core.read)
    base=DirectBudget()
    rows=[]
    unrestricted=[]
    timing=[]
    for ki,kind in enumerate(KINDS+EXTRA):
        for j in range(args.seeds_per_kind):
            seed=35000+100*ki+j
            world,laws,query,p=fixture(core,kind,seed)
            expected=core.read(world,laws,SCOPE,query.subject,budget=4096)
            if kind in EXTRA:
                assert expected.status==kind,(kind,expected.status)
            full=read(binding,world,laws,query.subject,base)
            assert full.status=="returned" and full.answer==expected,(kind,seed,full)
            unrestricted.append({"kind":kind,"seed":seed,"oracle_status":expected.status,
                                 "visible_units":full.cost.visible_units,
                                 "map_visible_units":full.cost.map_visible_units,
                                 "trace_validation_units":full.cost.validation_units,
                                 "lookups":full.cost.lookup_calls,
                                 "rows_exposed":full.cost.rows_exposed,
                                 "captured_unique_rows":len(full.observations),
                                 "trace_rows":full.cost.trace_rows_checked,
                                 "traces":len(expected.traces),
                                 "trace_count_upper_bound":full.trace_count_upper_bound,
                                 "trace_reference_upper_bound":full.trace_row_reference_upper_bound})
            for cap in CAPS:
                result=read(binding,world,laws,query.subject,replace(base,max_visible_units=cap))
                assert result.cost.visible_units<=cap
                exact=result.answer==expected
                wrong=result.answer is not None and not exact and result.answer.status!="deferred"
                assert not wrong,(kind,seed,cap,result.status)
                rows.append({"kind":kind,"seed":seed,"visible_cap":cap,"exact":exact,
                             "wrong":wrong,"facade_status":result.status,
                             "upstream_status":result.answer.status if result.answer else "not_returned",
                             "visible_units":result.cost.visible_units})
            # Observational timing excludes binding/source loading and fixture
            # construction for all arms; each result uses the same fixed map.
            arms={
                "bare_upstream":lambda:core.read(world,laws,SCOPE,query.subject,budget=base.max_states_per_law),
                "bounded_direct_facade":lambda:read(binding,world,laws,query.subject,base),
                "goa_path_trie_verified":lambda:one_shot(world,laws,query,p,100000,(1,2),"path_trie"),
            }
            measured={name:[] for name in arms}
            for repeat in range(args.timing_repeats):
                order=list(arms)
                order=order[repeat%len(order):]+order[:repeat%len(order)]
                for name in order:
                    t=perf_counter_ns()
                    answer=arms[name]()
                    measured[name].append((perf_counter_ns()-t)/1e6)
            timing.append({"kind":kind,"seed":seed,
                           **{name+"_median_ms":median(ms) for name,ms in measured.items()}})
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["visible_cap"]].append(r)
        grouped["ALL",r["visible_cap"]].append(r)
    summaries=[]
    for (kind,cap),values in sorted(grouped.items()):
        summaries.append({"kind":kind,"visible_cap":cap,"attempts":len(values),
                          "exact_upstream_answer":sum(r["exact"] for r in values),
                          "wrong_definitive":sum(r["wrong"] for r in values),
                          "median_visible_units":median(r["visible_units"] for r in values),
                          "facade_status":dict(Counter(r["facade_status"] for r in values))})
    report={"scope":"actual exact upstream HKB Ultimate read with bounded facade; synthetic maps; no native transport",
            "hkb_core_sha256":PINNED_CORE_SHA256,
            "fixtures":len(unrestricted),"attempts":len(rows),
            "unrestricted_exact":len(unrestricted),"wrong_definitive":sum(r["wrong"] for r in rows),
            "upstream_status_counts":dict(Counter(r["oracle_status"] for r in unrestricted)),
            "visible_cap_is_not_total_proof_work":True,
            "median_visible_units":median(r["visible_units"] for r in unrestricted),
            "median_map_visible_units":median(r["map_visible_units"] for r in unrestricted),
            "median_trace_validation_units":median(r["trace_validation_units"] for r in unrestricted),
            "median_timing_ms":{k:median(r[k] for r in timing) for k in timing[0] if k.endswith("_ms")},
            "timing_repeats_per_fixture":args.timing_repeats,
            "summary":summaries,"unrestricted":unrestricted,"timing":timing,
            "limits":"Visible operation meter excludes internal HKB proof computation; branch-state and row caps bound upstream trace shape, not exact internal work. Trace reference acceptance checked after upstream materialization. Observed timings are local and not equal physical budgets. Direct HKB retains actual supported/dependent/collision statuses."}
    if args.json:
        args.json.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("summary","unrestricted","timing")}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
