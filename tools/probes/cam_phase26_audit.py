"""Audit induced PPR paths, raw retained recalls and default parent parity."""
import argparse,gzip,json
from collections import Counter
from pathlib import Path


def audit(fixtures,parent):
    totals=Counter();modes={"single":Counter(),"context":Counter()}
    p={r["seed"]:r for r in parent}
    for r in fixtures:
        raw_graph={(x["key"],x["source_cue"]):x["native"] for x in p[r["seed"]]["graph"]}
        raw_lang={(x["key"],x["physical_tick"]):x for x in p[r["seed"]]["language"]}
        adj=r["resident_edges"]
        distinct_ticks=set()
        for x in r["graph"]:
            m=modes[x["mode"]];allowed=set(x["decision"]["allowed_ids"])
            native=x["native"];out=x["ppr"];chain=out["multi_hop_chain_ids"]
            assert native==raw_graph[(x["key"],x["source_cue"])]
            assert set(out["ranked_episode_ids"]+chain)<=allowed
            assert not out["concept_chain"]
            assert all(str(v) in adj[str(u)] for u,v in zip(chain,chain[1:]))
            assert x["receipts"][1]["ranked_ids"]==out["ranked_episode_ids"]
            assert x["receipts"][1]["chain"]==chain
            m.update(queries=1,allowed_nonempty=int(bool(allowed)),native_nonempty=int(bool(native["ranked_episode_ids"])),
                native_ineligible=int(any(i not in allowed for i in native["ranked_episode_ids"])),
                scoped_nonempty=int(bool(out["ranked_episode_ids"])),scoped_chains=int(bool(chain)),
                native_concept_paths=int(bool(native["concept_chain"])))
        for x in r["language"]:
            allowed=set(x["decision"]["allowed_ids"]);tick=(x["key"],x["physical_tick"])
            distinct_ticks.add(tick)
            assert all(x[k]==v for k,v in raw_lang[tick].items())
            assert all(v<=x["raw_votes"].get(t,0)+1e-12 for t,v in x["scoped_votes"].items())
            if x["receipts"]:
                rr=x["receipts"][0]
                assert rr["before"]==x["raw_diagnostics"]["recalled_episode_ids"]
                assert rr["retained"]==x["raw_diagnostics"]["retained_previous_tick"]
                assert set(rr["after"])<=allowed
                totals["actual_consumer_receipts"]+=1
                totals["retained_consumer_receipts"]+=int(rr["retained"])
            else:
                assert not x["scoped_votes"]
            totals.update(language_cases=1,raw_vote_cases=int(bool(x["raw_votes"])),scoped_vote_cases=int(bool(x["scoped_votes"])),
                unknown_conflict_raw_vote_cases=int(x["decision"]["status"]!="known" and bool(x["raw_votes"])))
            if x["decision"]["status"]!="known":assert not x["scoped_votes"]
        totals["distinct_physical_consumer_ticks"]+=len(distinct_ticks)
        totals["default_parent_graph_cases"]+=len(raw_graph)
        totals["default_parent_physical_tick_cases"]+=len(raw_lang)
        for x in r["generation"]:
            b,a=x["baseline"],x["scoped"]
            totals.update(free_rollouts=2,free_ticks=b["physical_ticks"]+a["physical_ticks"],
                          free_correct=b["completed_correct"]+a["completed_correct"])
            for receipt in x["receipts"]:totals["free_scope_"+receipt.get("kind","direct")]+=1
    return dict(status="AUDITED_NATIVE_DHT_GRAPH_CONSUMER",source_sha256=fixtures[0]["source_sha256"],
        parent_source_sha256=parent[0]["source_sha256"],graph={k:dict(v) for k,v in modes.items()},
        totals=dict(totals),G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--current",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(json.loads(a.current.read_text())["fixtures"],json.loads(a.parent.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
