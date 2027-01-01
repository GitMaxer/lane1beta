"""Reconcile raw actual-Atlas root, HKB root and read fingerprints."""
from pathlib import Path
import json
from collections import defaultdict
def read(name):return [json.loads(l)for l in (Path(__file__).parent/name).read_text().splitlines() if l]
def signatures(x):return tuple((s["root"],s["atlas_root"],s["generation"],s.get("full_pin"),s.get("protected"))for s in x["steps"])
if __name__=="__main__":
    primary=read("results.jsonl");group=defaultdict(list)
    for x in primary:group[x["source_receipts"]].append(x)
    assert len(group)==3
    for g in group.values():
        assert {x["kind"]for x in g}=={"compact","strict","persistent"} and len(g)==3
        assert len({(x["atlas_initial_root"],x["initial_hkb_root"],signatures(x),tuple(r["pin"]for r in x["reads"]))for x in g})==1
        assert all(all(r["exact"]for r in x["rollbacks"])for x in g)
    peak=read("results_peak.jsonl");assert {x["kind"]for x in peak}=={"compact","strict","persistent"} and len(peak)==3
    assert len({(signatures(x),x["read"]["pin"])for x in peak})==1
    shared=read("results_shared.jsonl");assert len(shared)==1
    baseline=next(x for x in group[2400]if x["kind"]=="persistent")
    new=shared[0]
    assert (baseline["atlas_initial_root"],baseline["initial_hkb_root"],signatures(baseline),[r["pin"]for r in baseline["reads"]])==(
        new["atlas_initial_root"],new["initial_hkb_root"],signatures(new),[r["pin"]for r in new["reads"]])
    assert all(r["exact"]for r in new["rollbacks"])
    print("Exact issued Atlas/HKB generations:",sum(len(x["steps"])for x in primary+peak+shared))
