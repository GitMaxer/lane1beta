"""Reconcile raw matched panels without rerunning expensive source experiments."""
from pathlib import Path
import json
from collections import defaultdict

def read(name):return [json.loads(line) for line in (Path(__file__).parent/name).read_text().splitlines() if line]

def panel(rows,kinds,world_count):
    grouped=defaultdict(list)
    for row in rows:grouped[(row["seed"],row["n"])].append(row)
    assert len(grouped)==world_count
    for _key,group in grouped.items():
        assert set(kinds)=={x["kind"] for x in group} and len(group)==len(kinds)
        assert len({tuple((s["root"],s["generation"],s.get("full_pin"),s.get("slots"),s.get("protected")) for s in x["steps"]) for x in group})==1
        if "boot" in group[0]:
            assert len({x["boot"]["root"] for x in group})==1
            assert all(all(r["exact_identity"] for r in x["rollbacks"]) for x in group)
    return grouped

if __name__=="__main__":
    rss=panel(read("results_rss.jsonl"),("old","compact","key"),3)
    traced=panel(read("results_trace.jsonl"),("old","compact","key"),2)
    focused=panel(read("results_first_controls.jsonl")+read("results_first_undo.jsonl"),("old","compact","key","first"),2)
    print("Matched world groups:",len(rss),len(traced),len(focused))
    print("Exact issued generations:",sum(len(x["steps"]) for groups in (rss,traced,focused) for group in groups.values() for x in group))
